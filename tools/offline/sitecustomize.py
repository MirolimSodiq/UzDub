import os
import sys
from pathlib import Path

if os.getenv("DUB_OFFLINE")=="1":
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from pipeline_state import activate_offline
    activate_offline()
