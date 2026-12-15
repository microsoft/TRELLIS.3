"""Explicit CPU reference of the CuMesh voxel27 algorithm; never a CUDA fallback."""

from itertools import product

import numpy as np


KIND_NAMES = {0: "insufficient", 1: "edge_seed", 2: "uncertain",
              3: "rejected_query_distance", 4: "junction_support", 5: "direction_degenerate"}


def _positive_limits(**values):
    if any(isinstance(value, bool) or not np.isfinite(value) or value <= 0 for value in values.values()):
        raise ValueError("positive finite topology thresholds required")


def fit_endpoint_line(points):
    """Orthogonal line fit in voxel units; retain finite segment support."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("line fitting requires at least two finite XYZ points")
    center = points.mean(0)
    centered = points - center
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered / len(points))
    direction = axes[:, -1]
    if direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction
    projected = centered @ direction
    distances = np.linalg.norm(centered - projected[:, None] * direction, axis=1)
    interval = np.array([projected.min(), projected.max()])
    return {"center": center, "direction": direction, "eigenvalues": eigenvalues,
            "segment": center + interval[:, None] * direction, "span": float(np.ptp(interval)),
            "rms": float(np.sqrt(np.mean(distances ** 2))), "max_error": float(distances.max())}


def fit_vertex_line_qem(initial_vertices, line_centers, line_directions, incident_vertices, *, rcond=1e-6):
    """Minimize equal-weight incident-line quadrics, preserving the seed in null directions."""
    initial_vertices = np.asarray(initial_vertices, dtype=np.float64)
    line_centers = np.asarray(line_centers, dtype=np.float64)
    line_directions = np.asarray(line_directions, dtype=np.float64)
    if (initial_vertices.ndim != 2 or initial_vertices.shape[1] != 3
            or line_centers.ndim != 2 or line_centers.shape[1] != 3 or line_directions.shape != line_centers.shape
            or len(incident_vertices) != len(line_centers)
            or not all(np.isfinite(value).all() for value in (initial_vertices, line_centers, line_directions))
            or not np.isfinite(rcond) or not 0 < rcond < 1):
        raise ValueError("finite XYZ vertices/lines, matching incidence and rcond in (0,1) required")
    lengths = np.linalg.norm(line_directions, axis=1)
    if (lengths <= 1e-12).any():
        raise ValueError("QEM requires nonzero line directions")
    directions = line_directions / lengths[:, None]
    matrices = np.zeros((len(initial_vertices), 3, 3))
    right = np.zeros_like(initial_vertices)
    energy = np.zeros(len(initial_vertices))
    counts = np.zeros(len(initial_vertices), dtype=np.int32)
    for center, direction, incident in zip(line_centers, directions, incident_vertices):
        indices = np.asarray(incident)
        if (indices.ndim != 1 or (len(indices) and (not np.issubdtype(indices.dtype, np.integer)
                or indices.min() < 0 or indices.max() >= len(initial_vertices)))):
            raise ValueError("incident vertex IDs must be valid integer indices")
        indices = np.unique(indices).astype(np.int64)
        projector = np.eye(3) - np.outer(direction, direction)
        offsets = (center - initial_vertices[indices]) @ projector
        matrices[indices] += projector
        right[indices] += offsets
        energy[indices] += (offsets ** 2).sum(1)
        counts[indices] += 1
    eigenvalues, eigenvectors = np.linalg.eigh(matrices)
    observable = eigenvalues > rcond * eigenvalues[:, -1:]
    coefficients = np.einsum("nji,nj->ni", eigenvectors, right)
    coefficients = np.divide(coefficients, eigenvalues, out=np.zeros_like(coefficients), where=observable)
    displacement = np.einsum("nij,nj->ni", eigenvectors, coefficients)
    final_energy = np.maximum(energy - 2 * (displacement * right).sum(1)
                              + np.einsum("ni,nij,nj->n", displacement, matrices, displacement), 0.)
    rms_before = np.sqrt(np.divide(energy, counts, out=np.full(len(counts), np.nan), where=counts > 0))
    rms_after = np.sqrt(np.divide(final_energy, counts, out=np.full(len(counts), np.nan), where=counts > 0))
    return {"vertices": initial_vertices + displacement, "rank": observable.sum(1), "line_count": counts,
            "eigenvalues": eigenvalues, "rms_before": rms_before, "rms_after": rms_after}


def classify_voxel_endpoint_neighborhoods(points, vectors, *, band=2.5, line_rms=.05, voxel_center_distance=1.,
                                          max_line_eigenvalue_ratio=.15, min_line_span=.5):
    """Classify individual lattice voxels using only active endpoints in their 3x3x3 neighborhood."""
    _positive_limits(max_line_eigenvalue_ratio=max_line_eigenvalue_ratio, min_line_span=min_line_span)
    if max_line_eigenvalue_ratio >= 1:
        raise ValueError("max_line_eigenvalue_ratio must be below one")
    points, vectors = np.asarray(points, dtype=np.float64), np.asarray(vectors, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or vectors.shape != points.shape
            or not np.isfinite(points).all() or not np.isfinite(vectors).all()
            or not np.isfinite(band) or band <= 0 or not np.isfinite(line_rms) or line_rms <= 0
            or not np.isfinite(voxel_center_distance) or voxel_center_distance <= 0):
        raise ValueError("finite lattice XYZ points/vectors and positive band/error limits required")
    coordinates = np.floor(points + 1e-6).astype(np.int64)
    if len(points) and not np.allclose(points - coordinates, points[0] - coordinates[0], atol=1e-6, rtol=0):
        raise ValueError("queries must lie on a unit voxel lattice")
    if len(np.unique(coordinates, axis=0)) != len(points):
        raise ValueError("duplicate voxel coordinates")
    active_ids = np.flatnonzero(np.linalg.norm(vectors, axis=1) < band)
    active_coords = coordinates[active_ids]
    lookup = {tuple(coordinate): index for index, coordinate in enumerate(active_coords)}
    offsets = np.array(list(np.ndindex(3, 3, 3)), dtype=np.int64) - 1
    neighbors = np.full((len(active_ids), 27), -1, dtype=np.int32)
    for index, coordinate in enumerate(active_coords):
        neighbors[index] = [lookup.get(tuple(neighbor), -1) for neighbor in coordinate + offsets]
    counts = (neighbors >= 0).sum(1)
    endpoints = points[active_ids] + vectors[active_ids]
    kinds = np.zeros(len(active_ids), dtype=np.int8)
    errors = np.full(len(active_ids), np.nan)
    spans = np.zeros(len(active_ids))
    center_distances = np.full(len(active_ids), np.nan)
    ratios = np.full(len(active_ids), np.nan)
    fits = {}
    for index in np.flatnonzero(counts >= 4):
        fitted = fit_endpoint_line(endpoints[neighbors[index][neighbors[index] >= 0]])
        errors[index], spans[index] = fitted["rms"], fitted["span"]
        ratios[index] = max(fitted["eigenvalues"][1], 0.) / max(fitted["eigenvalues"][2], 1e-30)
        kinds[index] = 2 if fitted["rms"] > line_rms or ratios[index] > max_line_eigenvalue_ratio else 1
        if fitted["span"] < min_line_span or fitted["eigenvalues"][2] <= 1e-12:
            kinds[index] = 5
        if kinds[index] == 1:
            center_distances[index] = np.linalg.norm(np.cross(
                points[active_ids[index]] - fitted["center"], fitted["direction"]))
            if center_distances[index] >= voxel_center_distance:
                kinds[index] = 3
        fits[int(index)] = fitted
    return {"active_ids": active_ids, "coordinates": active_coords, "endpoints": endpoints, "neighbors": neighbors,
            "neighbor_counts": counts, "kinds": kinds, "line_rms": errors, "line_span": spans,
            "line_eigenvalue_ratio": ratios, "voxel_line_distance": center_distances, "fits": fits}


def sparse_fragment_pairs(fragments, *, cell_size, extension, predicate=lambda a, b: True,
                          max_candidate_pairs=8_000_000, max_candidates_per_sample=4096):
    """Bounded segment-sampling hash, not an all-pairs fragment comparison."""
    _positive_limits(cell_size=cell_size, extension=extension, max_candidate_pairs=max_candidate_pairs,
                     max_candidates_per_sample=max_candidates_per_sample)
    cells = {}
    entries = []
    for line, fit in enumerate(fragments):
        low, high = fit["segment"] @ fit["direction"] - fit["center"] @ fit["direction"]
        low, high = min(low, high) - extension, max(low, high) + extension
        steps = max(1, int(np.ceil((high - low) / cell_size)))
        for t in np.linspace(low, high, steps + 1):
            cell = tuple(np.floor((fit["center"] + t * fit["direction"]) / cell_size).astype(np.int64))
            entries.append((line, cell))
            cells.setdefault(cell, []).append(line)
    pairs, raw = set(), 0
    offsets = list(product((-1, 0, 1), repeat=3))
    for line, cell in entries:
        visited = 0
        for offset in offsets:
            for other in cells.get(tuple(a + b for a, b in zip(cell, offset)), ()):
                visited += 1
                if visited > max_candidates_per_sample:
                    raise RuntimeError("topology max_candidates_per_sample exceeded")
                if other > line and predicate(fragments[line], fragments[other]):
                    raw += 1
                    if raw > max_candidate_pairs:
                        raise RuntimeError("topology max_candidate_pairs exceeded")
                    pairs.add((line, other))
    return sorted(pairs)


def junction_graph_from_fragments(fragments, endpoints, *, junction_angle_degrees=20.,
                                  junction_min_line_span=3.,
                                  junction_distance=.25, junction_extension=4.,
                                  junction_support_radius=5., junction_cluster_radius=.5,
                                  qem_rcond=1e-6, max_candidate_pairs=8_000_000,
                                  max_candidates_per_sample=4096, max_rounds=256):
    """Positive finite, supported intersections and bounded, common-QEM clusters."""
    _positive_limits(junction_angle_degrees=junction_angle_degrees, junction_distance=junction_distance,
        junction_extension=junction_extension, junction_support_radius=junction_support_radius,
        junction_cluster_radius=junction_cluster_radius, junction_min_line_span=junction_min_line_span,
        qem_rcond=qem_rcond, max_rounds=max_rounds)
    if junction_angle_degrees >= 90 or qem_rcond >= 1:
        raise ValueError("junction angle must be below 90 and qem_rcond below one")
    cosine_limit = np.cos(np.deg2rad(junction_angle_degrees))

    def supported(fit, point):
        relative = point - fit["center"]
        t = relative @ fit["direction"]
        interval = (fit["segment"] - fit["center"]) @ fit["direction"]
        return (np.linalg.norm(np.cross(relative, fit["direction"])) <= junction_distance + 1e-10
                and interval.min() - junction_extension - 1e-10 <= t <= interval.max() + junction_extension + 1e-10
                and np.linalg.norm(endpoints[fit["sample_ids"]] - point, axis=1).min() <= junction_support_radius + 1e-10)

    def intersection(a, b):
        if min(a["span"], b["span"]) < junction_min_line_span:
            return None
        cosine = float(a["direction"] @ b["direction"])
        if abs(cosine) > cosine_limit:
            return None
        delta = b["center"] - a["center"]
        da, db = delta @ a["direction"], delta @ b["direction"]
        ta, tb = (da - cosine * db) / (1 - cosine**2), (cosine * da - db) / (1 - cosine**2)
        pa, pb = a["center"] + ta * a["direction"], b["center"] + tb * b["direction"]
        point = (pa + pb) * .5
        if np.linalg.norm(pa - pb) > junction_distance or not supported(a, point) or not supported(b, point):
            return None
        return point

    pairs = sparse_fragment_pairs(fragments, cell_size=max(junction_extension, junction_distance, 1.),
        extension=junction_extension, predicate=lambda a, b: intersection(a, b) is not None,
        max_candidate_pairs=max_candidate_pairs, max_candidates_per_sample=max_candidates_per_sample)
    points = np.array([intersection(fragments[a], fragments[b]) for a, b in pairs]).reshape(-1, 3)
    cells = {}
    for index, point in enumerate(points):
        cells.setdefault(tuple(np.floor(point / junction_cluster_radius).astype(np.int64)), []).append(index)
    candidate_labels = np.full(len(points), -1, dtype=np.int32)
    initial, incident, rejected = [], [[] for _ in fragments], 0
    offsets = list(product((-1, 0, 1), repeat=3))
    nearby = []
    for point in points:
        cell = np.floor(point / junction_cluster_radius).astype(np.int64)
        candidates = [index for offset in offsets for index in cells.get(tuple(cell + offset), ())]
        if len(candidates) > max_candidates_per_sample:
            raise RuntimeError("topology max_candidates_per_sample exceeded")
        nearby.append([index for index in candidates if np.linalg.norm(points[index] - point) <= junction_cluster_radius])
    rounds = 0
    while (candidate_labels < 0).any():
        unassigned = np.flatnonzero(candidate_labels < 0)
        seeds = {int(i) for i in unassigned if not any(j < i and candidate_labels[j] < 0 for j in nearby[i])}
        for i in unassigned:
            candidates = seeds.intersection(nearby[i])
            if candidates:
                candidate_labels[i] = min(candidates)
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError("topology max_rounds exceeded in bounded junction clustering")
    for seed in sorted(set(candidate_labels.tolist())):
        point = points[seed]
        members = np.flatnonzero(candidate_labels == seed)
        lines = sorted({line for index in members for line in pairs[index]})
        qem = fit_vertex_line_qem(point[None], np.array([fragments[i]["center"] for i in lines]),
            np.array([fragments[i]["direction"] for i in lines]), [[0] for _ in lines], rcond=qem_rcond)
        final = qem["vertices"][0]
        if (qem["rank"][0] < 3 or np.linalg.norm(final - point) > junction_cluster_radius
                or any(np.linalg.norm(points[index] - final) > junction_cluster_radius for index in members)
                or any(not supported(fragments[line], final) for line in lines)):
            rejected += 1
            continue
        label = len(initial)
        initial.append(point)
        for line in lines:
            incident[line].append(label)
    initial = np.array(initial).reshape(-1, 3)
    qem = fit_vertex_line_qem(initial, np.array([f["center"] for f in fragments]).reshape(-1, 3),
        np.array([f["direction"] for f in fragments]).reshape(-1, 3), incident, rcond=qem_rcond)
    vertices = qem["vertices"]
    edge_pairs = set()
    group_vertex_pairs = np.full((len(fragments), 2), -1, dtype=np.int32)
    for index, (fit, ids) in enumerate(zip(fragments, incident)):
        ordered = sorted(ids, key=lambda i: (float((vertices[i] - fit["center"]) @ fit["direction"]), i))
        if len(ids) == 2:
            group_vertex_pairs[index] = sorted(ids)
        for first, second in zip(ordered, ordered[1:]):
            if np.linalg.norm(vertices[first] - vertices[second]) > 1e-6:
                edge_pairs.add(tuple(sorted((first, second))))
    return {"initial_vertices": initial, "vertices": vertices, "incident_vertices": incident,
            "group_vertex_pairs": group_vertex_pairs, "edges": np.array(sorted(edge_pairs), dtype=np.int32).reshape(-1, 2),
            **{f"vertex_qem_{key}": value for key, value in qem.items() if key != "vertices"},
            "junction_candidates": len(pairs), "rejected_junctions": rejected}


def cluster_voxel_endpoint_graph(points, vectors, *, band=2.5, line_rms=.05,
                                  merged_line_rms=.05, max_line_eigenvalue_ratio=.15, min_line_span=.5,
                                  angle_degrees=8., line_distance=.25, max_gap=2.5, voxel_center_distance=1.,
                                  junction_angle_degrees=20., junction_min_line_span=3., junction_distance=.25, junction_extension=4.,
                                  junction_support_radius=5., junction_cluster_radius=.5, qem_rcond=1e-6,
                                  max_candidate_pairs=8_000_000, max_candidates_per_sample=4096, max_rounds=256):
    """Edge-first extraction; the explicit CPU oracle is never a production fallback."""
    if any(not np.isfinite(value) or value <= 0 for value in (angle_degrees, line_distance, max_gap)) or angle_degrees >= 90:
        raise ValueError("positive edge thresholds and angle below 90 degrees required")
    _positive_limits(merged_line_rms=merged_line_rms, max_rounds=max_rounds)
    result = classify_voxel_endpoint_neighborhoods(points, vectors, band=band, line_rms=line_rms,
        voxel_center_distance=voxel_center_distance, max_line_eigenvalue_ratio=max_line_eigenvalue_ratio,
        min_line_span=min_line_span)
    kinds, neighbors, endpoints = result["kinds"], result["neighbors"], result["endpoints"]
    edge_ids = np.flatnonzero(kinds == 1)
    groups = {int(index): {"fit": result["fits"][int(index)], "members": np.array([index]),
                          "sample_ids": np.unique(neighbors[index][neighbors[index] >= 0])} for index in edge_ids}
    parent = np.arange(len(kinds))
    versions = np.zeros(len(kinds), dtype=np.int64)
    cosine_limit = np.cos(np.deg2rad(angle_degrees))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return int(index)

    def compatibility(first, second):
        cosine = abs(float(first["direction"] @ second["direction"]))
        if cosine < cosine_limit:
            return None
        lateral = max(float(np.linalg.norm(np.cross(source["segment"] - target["center"], target["direction"]), axis=1).max())
                      for source, target in ((first, second), (second, first)))
        if lateral > line_distance:
            return None
        first_interval = first["segment"] @ first["direction"]
        second_interval = second["segment"] @ first["direction"]
        gap = max(float(first_interval.min() - second_interval.max()), float(second_interval.min() - first_interval.max()), 0.)
        if gap > max_gap:
            return None
        return 1 - cosine + lateral / line_distance + gap / max_gap

    pairs = [(int(index), int(neighbor)) for index in edge_ids for neighbor in neighbors[index]
             if neighbor > index and int(neighbor) in groups]
    blocked, trace = set(), []
    rounds = unions = trials = rejected_geometry = rejected_rms = 0
    while True:
        mapped = sorted({tuple(sorted((root(first), root(second)))) for first, second in pairs if root(first) != root(second)})
        proposals = []
        for first, second in mapped:
            stamp = (first, second, int(versions[first]), int(versions[second]))
            if stamp in blocked:
                continue
            score = compatibility(groups[first]["fit"], groups[second]["fit"])
            if score is None:
                blocked.add(stamp)
                rejected_geometry += 1
            else:
                proposals.append((score, first, second))
        accepted = 0
        for score, first, second in sorted(proposals):
            first, second = sorted((root(first), root(second)))
            if first == second:
                continue
            stamp = (first, second, int(versions[first]), int(versions[second]))
            if stamp in blocked:
                continue
            if compatibility(groups[first]["fit"], groups[second]["fit"]) is None:
                blocked.add(stamp)
                rejected_geometry += 1
                continue
            support = np.union1d(groups[first]["sample_ids"], groups[second]["sample_ids"])
            fitted = fit_endpoint_line(endpoints[support])
            trials += 1
            passed = fitted["rms"] <= merged_line_rms
            trace.append({"roots": [first, second], "versions": list(stamp[2:]), "samples": len(support),
                          "rms": fitted["rms"], "accepted": bool(passed)})
            if not passed:
                blocked.add(stamp)
                rejected_rms += 1
                continue
            groups[first] = {"fit": fitted, "sample_ids": support,
                             "members": np.union1d(groups[first]["members"], groups[second]["members"])}
            del groups[second]
            parent[second] = first
            versions[first] += 1
            accepted += 1
        if not accepted:
            break
        rounds += 1
        unions += accepted
        if rounds > max_rounds:
            raise RuntimeError("topology max_rounds exceeded in edge merging")
    linelets = sorted(groups)
    bridge_pairs = sparse_fragment_pairs([groups[i]["fit"] for i in linelets],
        cell_size=max(max_gap, line_distance, 1.), extension=max_gap,
        predicate=lambda a, b: compatibility(a, b) is not None,
        max_candidate_pairs=max_candidate_pairs, max_candidates_per_sample=max_candidates_per_sample)
    bridge_pairs = [(linelets[a], linelets[b]) for a, b in bridge_pairs]
    bridge_rounds = bridge_unions = 0
    while True:
        proposals, best = {}, {}
        for index, (a, b) in enumerate(bridge_pairs):
            first, second = sorted((root(a), root(b)))
            if first == second or (first, second, int(versions[first]), int(versions[second])) in blocked:
                continue
            score = compatibility(groups[first]["fit"], groups[second]["fit"])
            if score is None:
                continue
            proposals[index] = (first, second)
            for line in (first, second):
                best[line] = min(best.get(line, (np.inf, -1)), (score, index))
        selected = [(index, a, b) for index, (a, b) in proposals.items()
                    if best[a][1] == index and best[b][1] == index]
        if not selected:
            break
        bridge_rounds += 1
        if bridge_rounds > max_rounds:
            raise RuntimeError("topology max_rounds exceeded in sparse linelet bridging")
        for index, first, second in selected:
            stamp = (first, second, int(versions[first]), int(versions[second]))
            support = np.union1d(groups[first]["sample_ids"], groups[second]["sample_ids"])
            fitted = fit_endpoint_line(endpoints[support])
            trials += 1
            passed = fitted["rms"] <= merged_line_rms
            trace.append({"roots": [first, second], "versions": list(stamp[2:]),
                          "samples": len(support), "rms": fitted["rms"],
                          "accepted": bool(passed), "stage": "bridge"})
            if not passed:
                blocked.add(stamp)
                rejected_rms += 1
                continue
            groups[first] = {"fit": fitted, "sample_ids": support,
                             "members": np.union1d(groups[first]["members"], groups[second]["members"])}
            del groups[second]
            parent[second] = first
            versions[first] += 1
            bridge_unions += 1
            unions += 1
    edge_labels = np.full(len(kinds), -1, dtype=np.int32)
    fragments = []
    for label, (stable, group) in enumerate(sorted(groups.items())):
        members = group["members"]
        edge_labels[members] = label
        fragments.append({**group["fit"], "members": members, "sample_ids": group["sample_ids"], "root": stable})
    graph = junction_graph_from_fragments(fragments, endpoints, junction_angle_degrees=junction_angle_degrees,
        junction_min_line_span=junction_min_line_span,
        junction_distance=junction_distance, junction_extension=junction_extension,
        junction_support_radius=junction_support_radius, junction_cluster_radius=junction_cluster_radius,
        qem_rcond=qem_rcond, max_candidate_pairs=max_candidate_pairs,
        max_candidates_per_sample=max_candidates_per_sample, max_rounds=max_rounds)
    vertices, edges = graph["vertices"], graph["edges"]
    incident_vertices = graph["incident_vertices"]
    vertex_labels = np.full(len(kinds), -1, dtype=np.int32)
    best_distance = np.full(len(kinds), np.inf)
    query_points = np.asarray(points)[result["active_ids"]]
    for label, vertex in enumerate(vertices):
        distance = np.linalg.norm(endpoints - vertex, axis=1)
        selected = ((distance <= junction_distance) & (distance < best_distance)
                    & (np.linalg.norm(query_points - vertex, axis=1) <= junction_support_radius))
        vertex_labels[selected] = label
        best_distance[selected] = distance[selected]
    kinds[(vertex_labels >= 0) & (kinds != 1)] = 4
    vertex_groups = [np.flatnonzero(vertex_labels == label) for label in range(len(vertices))]
    adjacency = [set() for vertex in vertices]
    for first, second in edges:
        adjacency[first].add(int(second))
        adjacency[second].add(int(first))
    triangles, degenerate = [], 0
    for first, second in edges:
        for third in sorted(adjacency[first] & adjacency[second]):
            if third <= second:
                continue
            triangle = [int(first), int(second), int(third)]
            normal = np.cross(vertices[second] - vertices[first], vertices[third] - vertices[first])
            if np.linalg.norm(normal) <= 1e-6:
                degenerate += 1
                continue
            if normal[np.argmax(np.abs(normal))] < 0:
                triangle[1], triangle[2] = triangle[2], triangle[1]
            triangles.append(triangle)
    result.update({"vertex_labels": vertex_labels, "edge_labels": edge_labels, "vertex_groups": vertex_groups,
                   "groups": fragments, **graph, "algorithm": "edge_first_voxel27", "algorithm_version": 2,
                   "kind_names": KIND_NAMES,
                   "edges": edges, "faces": np.array(triangles, dtype=np.int32).reshape(-1, 3),
                   "merge_trace": trace,
                   "stats": {"algorithm": "edge_first_voxel27", "algorithm_version": 2,
                             "active_voxels": len(kinds), "insufficient_neighbors": int((kinds == 0).sum()),
                             "vertex_candidate_voxels": int((kinds == 4).sum()), "junction_support_voxels": int((kinds == 4).sum()),
                             "uncertain_voxels": int((kinds == 2).sum()), "edge_candidate_voxels": int((kinds == 1).sum()),
                             "rejected_voxel_line_distance": int((kinds == 3).sum()),
                             "direction_degenerate_edge_voxels": int((kinds == 5).sum()),
                             "vertex_components": len(vertices), "edge_fragments": len(fragments), "refit_trials": trials,
                             "vertex_qem_full_rank": int((graph["vertex_qem_rank"] == 3).sum()),
                             "vertex_qem_rank_deficient": 0, "vertex_qem_without_lines": 0,
                             "junction_candidates": graph["junction_candidates"], "rejected_junctions": graph["rejected_junctions"],
                             "bridge_rounds": bridge_rounds, "bridge_unions": bridge_unions,
                             "bridge_candidates": len(bridge_pairs),
                             "accepted_unions": unions, "merge_rounds": rounds, "converged": True,
                             "rejected_geometry": rejected_geometry, "rejected_merged_rms": rejected_rms,
                             "fragment_vertex_incidence_histogram": {str(count): sum(len(incident) == count for incident in incident_vertices)
                                                                       for count in sorted({len(incident) for incident in incident_vertices})},
                             "graph_edges": len(edges), "triangle_cycles": len(triangles), "degenerate_cycles": degenerate}})
    return result
