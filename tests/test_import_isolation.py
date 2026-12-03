import subprocess
import sys


def test_import_gmcc_does_not_import_lenskit_or_torch():
    code = (
        "import sys, gmcc; "
        "assert 'lenskit' not in sys.modules, 'lenskit imported'; "
        "assert 'torch' not in sys.modules, 'torch imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
