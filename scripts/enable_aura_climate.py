"""Enable Αύρα's opt-in aquaplanet climate experiment, with a backup first."""
from datetime import datetime
from pathlib import Path
import shutil
import sys

from o2xygen.climate import default_climate, climate_fingerprint
from o2xygen.world import load_world, save_world

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data" / "worlds" / "白玫瑰" / "白玫瑰.oxygen"
world = load_world(path)
body = world.bodies["Αύρα"]
before = {name: (b.pos0.copy(), b.vel0.copy(), b.spin_phase_rad,
                 b.spin_axis.copy(), b.spin_rate_rad_s)
          for name, b in world.bodies.items()}
body.extra["climate"] = {
    "enabled": True,
    "resolution": "T21",
    "layers": 10,
    "timestep_s": 1800.0,
    "surface": "aquaplanet",
    "mixed_layer_depth_m": 50.0,
    "statistics_bin_s": 30.0 * 86400.0,
    "statistics_bins": 12,
}
backup = ROOT / ".data" / "backups" / ("climate-aura-" +
            datetime.now().strftime("%Y%m%d-%H%M%S") ) / path.name
backup.parent.mkdir(parents=True, exist_ok=False)
shutil.copy2(path, backup)
save_world(world, path)
for name, (p, v, phase, axis, rate) in before.items():
    b = world.bodies[name]
    assert (b.pos0 == p).all() and (b.vel0 == v).all()
    assert b.spin_phase_rad == phase and (b.spin_axis == axis).all()
    assert b.spin_rate_rad_s == rate
cfg = default_climate(body)
assert cfg is not None and cfg.surface == "aquaplanet"
print(f"saved {path}\nbackup {backup}\nconfig_hash {climate_fingerprint(body, cfg)}")
