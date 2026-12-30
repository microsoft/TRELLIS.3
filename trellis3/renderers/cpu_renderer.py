"""Mesa llvmpipe geometry renderer."""

import glob
import os
import threading
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F


class CpuGeometryRenderer:
    """Per-worker CPU rasterizer returning geometry-conditioning images."""

    OUTPUTS = {
        "whitemodel", "matcap", "ao", "xray", "depth", "normal", "mask",
    }
    _MAX_CACHED_TARGETS = 2

    def __init__(self, threads: int = 1):
        self._owner = (os.getpid(), threading.get_ident())
        self.threads = int(threads)
        self.context = None
        self.program = None
        self.ao_program = None
        self.ao_vertex_array = None
        self.ao_blur_program = None
        self.ao_blur_vertex_array = None
        self.targets = {}
        self.ao_targets = {}
        self.ao_blur_targets = {}

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(
            context=None, program=None, ao_program=None,
            ao_vertex_array=None, ao_blur_program=None,
            ao_blur_vertex_array=None, targets={}, ao_targets={},
            ao_blur_targets={}, _owner=None,
        )
        return state

    def close(self):
        """Release native objects only in the thread/process that created them."""
        if self.context is None or self._owner != (os.getpid(), threading.get_ident()):
            return
        with self.context:
            for cache in (self.targets, self.ao_targets, self.ao_blur_targets):
                for framebuffer, *textures in cache.values():
                    depth = framebuffer.depth_attachment
                    framebuffer.release()
                    for texture in textures:
                        texture.release()
                    if depth is not None:
                        depth.release()
                cache.clear()
            for name in ("ao_vertex_array", "ao_blur_vertex_array", "program", "ao_program", "ao_blur_program"):
                resource = getattr(self, name)
                if resource is not None:
                    resource.release()
                    setattr(self, name, None)
        self.context.release()
        self.context = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Interpreter teardown may already have removed native/module state.
            pass

    def _initialize(self):
        owner = (os.getpid(), threading.get_ident())
        if self.context is not None:
            if self._owner != owner:
                raise RuntimeError("CPU renderer contexts cannot cross processes or threads")
            return
        self._owner = owner
        vendor_files = glob.glob("/usr/share/glvnd/egl_vendor.d/*mesa*.json")
        if not vendor_files:
            raise RuntimeError("Mesa EGL is required for CPU geometry rendering")
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", vendor_files[0])
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")
        os.environ.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")
        os.environ.setdefault("LP_NUM_THREADS", str(self.threads))

        import moderngl

        for device_index in range(16):
            try:
                context = moderngl.create_standalone_context(
                    backend="egl", device_index=device_index,
                )
            except Exception:
                continue
            if "llvmpipe" in context.info["GL_RENDERER"].lower():
                self.context = context
                break
            context.release()
        if self.context is None:
            raise RuntimeError("Could not create a Mesa llvmpipe EGL context")

        self.program = self.context.program(
            vertex_shader="""
                #version 330
                uniform mat4 mvp;
                uniform mat4 world_to_camera;
                in vec3 position;
                out vec3 camera_position;
                void main() {
                    vec4 p = vec4(position, 1.0);
                    gl_Position = mvp * p;
                    camera_position = (world_to_camera * p).xyz;
                }
            """,
            fragment_shader="""
                #version 330
                uniform vec3 light_position;
                uniform float ambient;
                uniform float diffuse;
                uniform float specular;
                uniform float shininess;
                in vec3 camera_position;
                layout(location=0) out vec4 color_mask;
                layout(location=1) out vec4 normal_depth;
                void main() {
                    // Screen-space derivatives are constant on each triangle,
                    // giving true flat shading without interpolated vertex normals.
                    vec3 n = normalize(cross(dFdx(camera_position), dFdy(camera_position)));
                    vec3 view = normalize(-camera_position);
                    if (dot(n, view) < 0.0) n = -n;
                    vec3 light = normalize(light_position - camera_position);
                    vec3 half_vec = normalize(light + view);
                    float ndl = max(dot(n, light), 0.0);
                    float ndh = max(dot(n, half_vec), 0.0);
                    float shade = clamp(ambient + diffuse * ndl + specular * pow(ndh, shininess), 0.0, 1.0);
                    color_mask = vec4(shade, shade, shade, 1.0);
                    normal_depth = vec4(n, -camera_position.z);
                }
            """,
        )
        self.ao_program = self.context.program(
            vertex_shader="""
                #version 330
                out vec2 uv;
                void main() {
                    // Fullscreen triangle: (-1,-1), (3,-1), (-1,3).
                    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
                    uv = p;
                    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
                }
            """,
            fragment_shader="""
                #version 330
                uniform sampler2D geometry_texture;
                uniform vec2 focal;
                uniform float radius;
                uniform float bias;
                in vec2 uv;
                out float ao_out;

                const int SAMPLE_COUNT = 32;
                const float GOLDEN_ANGLE = 2.399963229728653;
                const float PLASTIC_CONJUGATE = 0.754877666246693;
                const float AO_INTENSITY = 1.5;

                vec3 camera_position(vec2 sample_uv, float depth) {
                    return vec3(
                        (sample_uv.x - 0.5) / focal.x * depth,
                        (sample_uv.y - 0.5) / focal.y * depth,
                        -depth
                    );
                }

                float hash12(vec2 p) {
                    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
                    p3 += dot(p3, p3.yzx + 33.33);
                    return fract((p3.x + p3.y) * p3.z);
                }

                void main() {
                    vec4 geometry = texture(geometry_texture, uv);
                    float depth = geometry.w;
                    if (depth <= 0.0) {
                        ao_out = 1.0;
                        return;
                    }

                    vec3 normal = normalize(geometry.xyz);
                    vec3 position = camera_position(uv, depth);
                    vec3 helper = abs(normal.z) < 0.999
                        ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
                    vec3 tangent = normalize(cross(helper, normal));
                    vec3 bitangent = cross(normal, tangent);

                    // A per-pixel rotation breaks the fixed Fibonacci spiral
                    // while preserving its low-discrepancy distribution.
                    float rotation = 6.28318530718 * hash12(gl_FragCoord.xy);
                    float effect_radius = max(radius, 1e-5);
                    float occlusion = 0.0;
                    float weight_sum = 0.0;

                    for (int i = 0; i < SAMPLE_COUNT; ++i) {
                        float u = (float(i) + 0.5) / float(SAMPLE_COUNT);
                        float radial = sqrt(u);
                        float z = sqrt(1.0 - u);
                        float phi = float(i) * GOLDEN_ANGLE + rotation;
                        vec3 kernel = vec3(radial * cos(phi), radial * sin(phi), z);
                        // Use a second low-discrepancy sequence for distance.
                        // Coupling distance to u makes every long ray grazing,
                        // which largely misses walls above the receiver plane.
                        float distance_u = fract((float(i) + 0.5) * PLASTIC_CONJUGATE);
                        float scale = mix(0.12, 1.0, distance_u * distance_u);
                        vec3 direction = tangent * kernel.x + bitangent * kernel.y + normal * kernel.z;
                        vec3 sample_position = position + direction * effect_radius * scale;

                        float sample_depth = max(-sample_position.z, 1e-5);
                        vec2 sample_uv = vec2(
                            0.5 + focal.x * sample_position.x / sample_depth,
                            0.5 + focal.y * sample_position.y / sample_depth
                        );
                        if (any(lessThan(sample_uv, vec2(0.0))) ||
                            any(greaterThanEqual(sample_uv, vec2(1.0)))) {
                            continue;
                        }

                        float scene_depth = texture(geometry_texture, sample_uv).w;
                        if (scene_depth <= 0.0) {
                            continue;
                        }
                        float depth_delta = abs(depth - scene_depth);
                        float range_weight = 1.0 - smoothstep(0.0, effect_radius, depth_delta);
                        float blocked = scene_depth < sample_depth - bias * effect_radius
                            ? 1.0 : 0.0;
                        occlusion += blocked * range_weight;
                        weight_sum += range_weight;
                    }
                    ao_out = clamp(
                        1.0 - AO_INTENSITY * occlusion / max(weight_sum, 1.0),
                        0.0, 1.0
                    );
                }
            """,
        )
        self.ao_program["geometry_texture"].value = 0
        self.ao_vertex_array = self.context.vertex_array(self.ao_program, [])
        self.ao_blur_program = self.context.program(
            vertex_shader="""
                #version 330
                out vec2 uv;
                void main() {
                    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
                    uv = p;
                    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
                }
            """,
            fragment_shader="""
                #version 330
                uniform sampler2D ao_texture;
                uniform sampler2D geometry_texture;
                uniform vec2 texel_size;
                uniform float radius;
                in vec2 uv;
                out float ao_out;

                void main() {
                    vec4 center = texture(geometry_texture, uv);
                    if (center.w <= 0.0) {
                        ao_out = 1.0;
                        return;
                    }
                    vec3 center_normal = normalize(center.xyz);
                    float sum = 0.0;
                    float weight_sum = 0.0;
                    // A 5x5 bilateral footprint suppresses the per-pixel
                    // kernel-rotation grain without bleeding across geometry
                    // silhouettes, depth breaks, or sharp normal changes.
                    for (int y = -2; y <= 2; ++y) {
                        for (int x = -2; x <= 2; ++x) {
                            vec2 sample_uv = uv + vec2(x, y) * texel_size;
                            vec4 sample_geometry = texture(geometry_texture, sample_uv);
                            if (sample_geometry.w <= 0.0) continue;
                            float spatial = exp(-0.5 * float(x * x + y * y) / 1.44);
                            float depth_weight = exp(
                                -abs(sample_geometry.w - center.w) / max(0.15 * radius, 1e-5)
                            );
                            float normal_weight = pow(
                                max(dot(center_normal, normalize(sample_geometry.xyz)), 0.0), 8.0
                            );
                            float weight = spatial * depth_weight * normal_weight;
                            sum += texture(ao_texture, sample_uv).r * weight;
                            weight_sum += weight;
                        }
                    }
                    ao_out = sum / max(weight_sum, 1e-6);
                }
            """,
        )
        self.ao_blur_program["ao_texture"].value = 0
        self.ao_blur_program["geometry_texture"].value = 1
        self.ao_blur_vertex_array = self.context.vertex_array(self.ao_blur_program, [])
        self.context.enable(moderngl.DEPTH_TEST)

    def _prepare_target_cache(self, cache, key):
        if key in cache:
            cache[key] = cache.pop(key)
        elif len(cache) >= self._MAX_CACHED_TARGETS:
            # Retain only a bounded set of native-resolution GL buffers.
            framebuffer, *textures = cache.pop(next(iter(cache)))
            depth = framebuffer.depth_attachment
            framebuffer.release()
            for texture in textures:
                texture.release()
            if depth is not None:
                depth.release()

    def _target(self, width: int, height: int):
        import moderngl

        key = (width, height)
        self._prepare_target_cache(self.targets, key)
        if key not in self.targets:
            color = self.context.texture(key, 4, dtype="f4")
            geometry = self.context.texture(key, 4, dtype="f4")
            geometry.filter = (moderngl.NEAREST, moderngl.NEAREST)
            geometry.repeat_x = False
            geometry.repeat_y = False
            depth = self.context.depth_renderbuffer(key)
            framebuffer = self.context.framebuffer((color, geometry), depth)
            self.targets[key] = framebuffer, color, geometry
        return self.targets[key]

    def _ao_target(self, width: int, height: int):
        key = (width, height)
        self._prepare_target_cache(self.ao_targets, key)
        if key not in self.ao_targets:
            texture = self.context.texture(key, 1, dtype="f4")
            texture.repeat_x = False
            texture.repeat_y = False
            framebuffer = self.context.framebuffer((texture,))
            self.ao_targets[key] = framebuffer, texture
        return self.ao_targets[key]

    def _ao_blur_target(self, width: int, height: int):
        key = (width, height)
        self._prepare_target_cache(self.ao_blur_targets, key)
        if key not in self.ao_blur_targets:
            texture = self.context.texture(key, 1, dtype="f4")
            framebuffer = self.context.framebuffer((texture,))
            self.ao_blur_targets[key] = framebuffer, texture
        return self.ao_blur_targets[key]

    @staticmethod
    def _projection(fov: float, aspect: float) -> np.ndarray:
        near, far = 0.01, 100.0
        focal = 1.0 / np.tan(fov / 2.0)
        matrix = np.zeros((4, 4), dtype=np.float32)
        matrix[0, 0] = focal
        matrix[1, 1] = focal * aspect
        matrix[2, 2] = -(far + near) / (far - near)
        matrix[2, 3] = -2.0 * far * near / (far - near)
        matrix[3, 2] = -1.0
        return matrix

    @staticmethod
    def _read(texture, height: int, width: int) -> torch.Tensor:
        array = np.frombuffer(texture.read(alignment=1), np.float32)
        return torch.from_numpy(array.reshape(height, width, 4).copy()).flip(0)

    @classmethod
    def _matcap(
        cls,
        depth: torch.Tensor,
        normal: torch.Tensor,
        mask: torch.Tensor,
        horizontal_fov: float,
        light_position: torch.Tensor,
        base_color: torch.Tensor,
        accent_color: torch.Tensor,
    ) -> torch.Tensor:
        """Colored studio shading driven by a randomized camera-relative point light."""
        position = cls._camera_positions(depth, horizontal_fov)
        view = F.normalize(-position, dim=-1, eps=1e-6)
        light = F.normalize(light_position.view(1, 1, 3) - position, dim=-1, eps=1e-6)
        half_vec = F.normalize(light + view, dim=-1, eps=1e-6)
        ndl = (normal * light).sum(-1).clamp(0.0, 1.0)
        ndh = (normal * half_vec).sum(-1).clamp(0.0, 1.0)
        facing = (normal * view).sum(-1).clamp(0.0, 1.0)
        diffuse = 0.18 + 0.62 * ndl
        highlight = 0.38 * ndh.pow(24.0)
        rim = 0.20 * (1.0 - facing).pow(2.0)
        rgb = diffuse.unsqueeze(-1) * base_color
        rgb = rgb + highlight.unsqueeze(-1) * accent_color + rim.unsqueeze(-1) * accent_color
        return (rgb.clamp(0.0, 1.0) * mask.unsqueeze(-1)).permute(2, 0, 1).contiguous()

    def _render_ambient_occlusion(
        self,
        geometry_texture,
        horizontal_fov: float,
        height: int,
        width: int,
        radius: float,
        bias: float,
    ) -> torch.Tensor:
        """Run normal-oriented Fibonacci SSAO as a fullscreen llvmpipe pass."""
        import moderngl

        framebuffer, raw_texture = self._ao_target(width, height)
        blur_framebuffer, blur_texture = self._ao_blur_target(width, height)
        fx = 0.5 / np.tan(horizontal_fov / 2.0)
        fy = fx * width / height
        geometry_texture.use(location=0)
        self.ao_program["focal"].value = (float(fx), float(fy))
        self.ao_program["radius"].value = float(radius)
        self.ao_program["bias"].value = float(bias)
        framebuffer.use()
        framebuffer.clear(1.0)
        self.context.disable(moderngl.DEPTH_TEST)
        try:
            self.ao_vertex_array.render(vertices=3)
            raw_texture.use(location=0)
            geometry_texture.use(location=1)
            self.ao_blur_program["texel_size"].value = (1.0 / width, 1.0 / height)
            self.ao_blur_program["radius"].value = float(radius)
            blur_framebuffer.use()
            blur_framebuffer.clear(1.0)
            self.ao_blur_vertex_array.render(vertices=3)
        finally:
            self.context.enable(moderngl.DEPTH_TEST)
        array = np.frombuffer(blur_texture.read(alignment=1), np.float32)
        return torch.from_numpy(array.reshape(height, width).copy()).flip(0)

    @staticmethod
    def _camera_positions(depth: torch.Tensor, horizontal_fov: float) -> torch.Tensor:
        height, width = depth.shape
        fx = 0.5 / np.tan(horizontal_fov / 2.0)
        fy = fx * width / height
        u = (torch.arange(width, dtype=depth.dtype) + 0.5) / width
        v = (torch.arange(height, dtype=depth.dtype) + 0.5) / height
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        return torch.stack([
            (uu - 0.5) / fx * depth,
            (0.5 - vv) / fy * depth,
            -depth,
        ], dim=-1)

    @staticmethod
    def _xray(
        front: torch.Tensor,
        back: torch.Tensor,
        mask: torch.Tensor,
        near_color: torch.Tensor,
        far_color: torch.Tensor,
    ) -> torch.Tensor:
        """Projected front-to-farthest surface span; diagnostic, not true material thickness."""
        span = (back - front).clamp_min(0.0) * mask
        valid = span[mask]
        scale = torch.quantile(valid, 0.95).clamp_min(1e-6) if valid.numel() else span.new_tensor(1.0)
        value = (span / scale).clamp(0.0, 1.0)
        mix = value.sqrt().unsqueeze(-1)
        rgb = (near_color * (1.0 - mix) + far_color * mix) * mix
        return (rgb * mask.unsqueeze(-1)).permute(2, 0, 1).contiguous()

    @staticmethod
    def _apply_ambient_occlusion(
        rgb: torch.Tensor,
        ao: torch.Tensor,
        strength: float,
    ) -> torch.Tensor:
        attenuation = (1.0 - float(strength) * (1.0 - ao)).clamp_min(0.0)
        return rgb * attenuation.unsqueeze(0)

    @torch.inference_mode()
    def render(
        self,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        camera_to_world: torch.Tensor,
        camera_angle_x: float,
        height: int,
        width: int,
        outputs: Sequence[str],
        render_options: Dict = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = tuple(outputs)
        render_options = {} if render_options is None else dict(render_options)
        unknown = set(outputs) - self.OUTPUTS
        if unknown:
            raise ValueError(f"Unknown CPU render outputs: {sorted(unknown)}")
        self._initialize()
        # Other renderer configurations can have another current context.
        with self.context:
            return self._render_current_context(
                vertices, faces, camera_to_world, camera_angle_x,
                height, width, outputs, render_options,
            )

    def _render_current_context(
        self, vertices, faces, camera_to_world, camera_angle_x,
        height, width, outputs, render_options,
    ):
        vertices = np.ascontiguousarray(vertices.float().cpu().numpy())
        faces = np.ascontiguousarray(faces.int().cpu().numpy())
        camera_to_world = np.ascontiguousarray(camera_to_world.float().cpu().numpy())
        world_to_camera = np.linalg.inv(camera_to_world).astype(np.float32)
        mvp = self._projection(float(camera_angle_x), width / height) @ world_to_camera

        light_position_world = np.asarray(
            render_options.get("light_position", camera_to_world[:3, 3]), dtype=np.float32,
        )
        light_position_camera = (world_to_camera @ np.append(light_position_world, 1.0))[:3].astype(np.float32)
        material = render_options.get("material", {})
        ao_strength = float(render_options.get("ao_strength", 0.0))

        vertex_buffer = self.context.buffer(vertices.tobytes())
        index_buffer = self.context.buffer(faces.tobytes())
        vertex_array = self.context.vertex_array(
            self.program,
            [(vertex_buffer, "3f", "position")],
            index_buffer=index_buffer,
            index_element_size=4,
        )
        framebuffer, color_texture, geometry_texture = self._target(width, height)
        try:
            self.program["mvp"].write(mvp.T.tobytes())
            self.program["world_to_camera"].write(world_to_camera.T.tobytes())
            self.program["light_position"].value = tuple(float(value) for value in light_position_camera)
            self.program["ambient"].value = float(material.get("ambient", 0.15))
            self.program["diffuse"].value = float(material.get("diffuse", 0.65))
            self.program["specular"].value = float(material.get("specular", 0.20))
            self.program["shininess"].value = float(material.get("shininess", 64.0))
            framebuffer.use()
            framebuffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            vertex_array.render()
            ao = None
            if "ao" in outputs or (
                ao_strength > 0.0 and set(outputs) & {"whitemodel", "matcap"}
            ):
                ao = self._render_ambient_occlusion(
                    geometry_texture, float(camera_angle_x), height, width,
                    radius=float(render_options.get("ao_radius", 0.08)),
                    bias=float(render_options.get("ao_bias", 0.03)),
                )
            color = self._read(color_texture, height, width) if set(outputs) & {
                "whitemodel", "mask", "matcap", "ao", "xray",
            } else None
            geometry = self._read(geometry_texture, height, width) if set(outputs) & {
                "depth", "normal", "matcap", "xray",
            } else None
            back_geometry = None
            if "xray" in outputs:
                framebuffer.use()
                self.context.depth_func = ">"
                try:
                    framebuffer.clear(0.0, 0.0, 0.0, 0.0, depth=0.0)
                    vertex_array.render()
                    back_geometry = self._read(geometry_texture, height, width)
                finally:
                    self.context.depth_func = "<"
        finally:
            vertex_array.release()
            index_buffer.release()
            vertex_buffer.release()

        result = {}
        mask = color[..., 3] > 0.5 if color is not None else None
        normal = geometry[..., :3] if geometry is not None else None
        depth = geometry[..., 3].clamp_min(0.0) if geometry is not None else None

        def apply_ao(rgb):
            if ao is None:
                return rgb
            return self._apply_ambient_occlusion(rgb, ao, ao_strength)

        if "whitemodel" in outputs:
            base_color = torch.as_tensor(
                render_options.get("base_color", (1.0, 1.0, 1.0)), dtype=torch.float32,
            ).view(3, 1, 1)
            rgb = color[..., :3].permute(2, 0, 1).contiguous() * base_color
            result["whitemodel"] = apply_ao(rgb).clamp(0.0, 1.0)
        if "mask" in outputs:
            result["mask"] = color[..., 3].contiguous()
        if "depth" in outputs:
            result["depth"] = depth.contiguous()
        if "normal" in outputs:
            result["normal"] = normal.contiguous()
        if "matcap" in outputs:
            base_color = torch.as_tensor(render_options.get("base_color", (0.32, 0.48, 0.72)))
            accent_color = torch.as_tensor(render_options.get("accent_color", (0.85, 0.92, 1.0)))
            rgb = self._matcap(
                depth, normal, mask, float(camera_angle_x),
                torch.from_numpy(light_position_camera), base_color, accent_color,
            )
            result["matcap"] = apply_ao(rgb).clamp(0.0, 1.0)
        if "ao" in outputs:
            result["ao"] = (ao * mask).unsqueeze(0).expand(3, -1, -1).contiguous()
        if "xray" in outputs:
            near_color = torch.as_tensor(render_options.get("near_color", (0.15, 0.25, 0.55)))
            far_color = torch.as_tensor(render_options.get("far_color", (0.90, 0.35, 0.15)))
            result["xray"] = self._xray(
                depth, back_geometry[..., 3].clamp_min(0.0), mask,
                near_color, far_color,
            )
        return result
