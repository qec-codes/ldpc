"""Generate the type stub for ldpc._order from the build tree.

usage: side_module_stub.py BUILD_PACKAGE_DIR MODULE OUTPUT_PYI

Import _core first as a top-level module from BUILD_PACKAGE_DIR so no installed or editable copy of ldpc is loaded.
This registers the PCM and enum types used in MODULE's signatures before nanobind generates the stub. A final pass
rewrites _core references to ldpc._core, where users import those types.
"""

import re
import sys
from pathlib import Path

package_dir, module, output = sys.argv[1], sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, package_dir)
import _core  # noqa: E402,F401  the first module's types, before the module's signatures are read

from nanobind import stubgen  # noqa: E402

stubgen.main(["-q", "-P", "-m", module, "-o", str(output)])
text = output.read_text()
text = re.sub(r"^import _core$", "import ldpc._core", text, flags=re.MULTILINE)
text = re.sub(r"(?<![\w.])_core\.", "ldpc._core.", text)
output.write_text(text)
