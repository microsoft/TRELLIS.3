"""Optional validation for packed sparse tensors."""
import os

DEBUG = os.environ.get('SPARSE_DEBUG') == '1'


def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug

