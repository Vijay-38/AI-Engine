import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.usage_tiers import UsageTierEngine

engine = UsageTierEngine.get_instance()
print("t1_core:", len(engine.t1_core))
print("t2_narrative:", len(engine.t2_narrative))
print("t3_descriptive:", len(engine.t3_descriptive))
print("t4_code:", len(engine.t4_code))
print("t5_cold:", len(engine.t5_cold))
print("Total tiers sum:", len(engine.t1_core) + len(engine.t2_narrative) + len(engine.t3_descriptive) + len(engine.t4_code) + len(engine.t5_cold))
