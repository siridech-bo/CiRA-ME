"""CiRA ME — Machine Profile Library (Phase F, 2026-07-19).

Static catalog of realistic machine simulator profiles. Each profile
defines the sensors present on the machine, the states it can be in,
and per-state signal-generation parameters used by
`services/machine_simulator.py`.

Design ref: docs/PLAN_2026-07-19_machine-simulator.md §3.

State parameters are `(mean, std_dev, sinusoid_amplitude, sinusoid_period_s)`.
A tuple of `None` in `per_sensor` means the sensor stays silent in that
state (e.g. "off" or "maintenance" — no publish at all). A special
`'chaos'` state ships with every profile and is handled specially by
the simulator service (see §3.7): normal signal generation runs on
top of periodic poison-message injection.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import random


# ── Types ────────────────────────────────────────────────────────────────


@dataclass
class SensorDef:
    name: str            # topic segment (regex ^[A-Za-z0-9_-]+$)
    unit: str            # 'bar', 'celsius', 'mm_s2', 'a', 'hz', 'percent'
    sample_rate_hz: float  # publish rate (Hz)
    # Phase H — non-empty means this sensor publishes multiple axes in ONE
    # MQTT payload (e.g. `{"x", "y", "z"}` on one topic). None / [] keeps
    # the legacy single-value behavior. Each channel is a JS-identifier-safe
    # string; the router demultiplexes into a multi-column CSV.
    channels: Optional[List[str]] = None


# Params tuple: (mean, std_dev, sinusoid_amplitude, sinusoid_period_s)
# When sinusoid_amplitude == 0 the signal is pure Gaussian around mean.
SensorParams = Optional[Tuple[float, float, float, float]]


@dataclass
class StateParams:
    # Per-sensor: params tuple, or None if the sensor is silent this state.
    per_sensor: Dict[str, SensorParams]
    # Optional fault spike probability per tick per sensor (0..1). Currently
    # unused by the simulator (Gaussian noise + sinusoid captures the vibes
    # for the demo), but the field stays here so we can wire in punch-spikes
    # in a follow-up without changing the profile schema.
    fault_spikes: Dict[str, float] = field(default_factory=dict)


@dataclass
class MachineProfile:
    id: str
    display_name: str
    icon: str              # mdi- name
    description: str
    sensors: List[SensorDef]
    states: Dict[str, StateParams]  # keys: 'off', 'idle', 'running', ...
    default_state: str

    def to_dict(self) -> dict:
        """JSON-safe projection for the /profiles endpoint."""
        return {
            'id': self.id,
            'display_name': self.display_name,
            'icon': self.icon,
            'description': self.description,
            'sensors': [
                {
                    'name': s.name,
                    'unit': s.unit,
                    'sample_rate_hz': s.sample_rate_hz,
                    # Phase H — surface channels so the frontend can render
                    # a multi-axis chip on the profile picker.
                    'channels': list(s.channels) if s.channels else None,
                }
                for s in self.sensors
            ],
            'states': sorted(list(self.states.keys())),
            'default_state': self.default_state,
        }


# ── Signal generator ─────────────────────────────────────────────────────

def sample(
    state_params: StateParams,
    sensor_name: str,
    t_seconds: float,
) -> Optional[float]:
    """Return a sample value for `sensor_name` under `state_params` at
    monotonic time `t_seconds`, or None if silent in this state.

    Signal model: sinusoid + Gaussian noise around `mean`. If
    `sinusoid_amplitude == 0`, drops the sinusoid term.
    """
    if state_params is None:
        return None
    params = state_params.per_sensor.get(sensor_name)
    if params is None:
        return None
    mean, std, amp, period = params
    # Guard tiny/zero periods so a bad table entry doesn't div-by-zero.
    if amp != 0 and period > 0:
        sine = amp * math.sin(2.0 * math.pi * (t_seconds / period))
    else:
        sine = 0.0
    noise = random.gauss(0.0, std) if std > 0 else 0.0
    return mean + sine + noise


def sample_multi_axis(
    state_params: StateParams,
    sensor_name: str,
    channels: List[str],
    t_seconds: float,
) -> Optional[dict]:
    """Sample each channel of a multi-axis sensor.

    Lookup convention: `state_params.per_sensor` holds one entry per
    `<sensor_name>.<channel>` (e.g. `accel.x`, `accel.y`, `accel.z`).
    Falls back to the bare `<sensor_name>` params for any channel that
    doesn't have its own entry so profiles can share one shape across
    axes without spelling out three identical rows.

    Returns a dict `{channel: float}` in the same order as `channels`, or
    None if the whole sensor is silent this state (all lookups miss).
    Missing individual channels are omitted from the payload — the
    router / storage layer treats them as empty cells.
    """
    if state_params is None or not channels:
        return None
    fallback = state_params.per_sensor.get(sensor_name)
    out = {}
    for ch in channels:
        key = f'{sensor_name}.{ch}'
        params = state_params.per_sensor.get(key, fallback)
        if params is None:
            continue
        mean, std, amp, period = params
        if amp != 0 and period > 0:
            sine = amp * math.sin(2.0 * math.pi * (t_seconds / period))
        else:
            sine = 0.0
        noise = random.gauss(0.0, std) if std > 0 else 0.0
        out[ch] = mean + sine + noise
    return out if out else None


# ── Common shorthand ─────────────────────────────────────────────────────
# A silent state (used for "off" / "maintenance"): every sensor param is None.
def _silent(sensors: List[SensorDef]) -> StateParams:
    return StateParams(per_sensor={s.name: None for s in sensors})


# Convenient tuple builder for tables: (mean, std) -> pure noise.
def _n(mean: float, std: float) -> SensorParams:
    return (float(mean), float(std), 0.0, 0.0)


# Sinusoid + noise: (mean, std, amp, period_s).
def _s(mean: float, std: float, amp: float, period: float) -> SensorParams:
    return (float(mean), float(std), float(amp), float(period))


# ── 3.1 Air Compressor ───────────────────────────────────────────────────

_COMPRESSOR_SENSORS = [
    SensorDef('pressure', 'bar', 1.0),
    SensorDef('temperature', 'celsius', 1.0),
    SensorDef('vibration', 'mm_s2', 5.0),
    SensorDef('current', 'a', 1.0),
]

_AIR_COMPRESSOR = MachineProfile(
    id='air_compressor',
    display_name='Air Compressor',
    icon='mdi-fan',
    description='Reciprocating air compressor — pressure, temp, vibration, current.',
    sensors=_COMPRESSOR_SENSORS,
    default_state='running',
    states={
        'idle': StateParams(per_sensor={
            'pressure':    _n(1.0, 0.05),
            'temperature': _n(25.0, 1.0),
            'vibration':   _n(0.3, 0.1),
            'current':     _n(0.5, 0.2),
        }),
        'running': StateParams(per_sensor={
            'pressure':    _s(4.0, 0.2, 2.0, 30.0),  # 4.0 + 2.0*sin(30s)
            'temperature': _n(55.0, 3.0),
            'vibration':   _n(2.5, 0.4),
            'current':     _n(15.0, 1.0),
        }),
        'loaded': StateParams(per_sensor={
            'pressure':    _n(6.8, 0.3),
            'temperature': _n(72.0, 3.0),
            'vibration':   _n(3.2, 0.5),
            'current':     _n(22.0, 1.5),
        }),
        'fault': StateParams(per_sensor={
            'pressure':    _n(3.5, 0.5),
            'temperature': _n(88.0, 4.0),
            'vibration':   _n(7.5, 1.2),   # bearing fault
            'current':     _n(27.0, 2.0),
        }),
        'maintenance': _silent(_COMPRESSOR_SENSORS),
        # chaos state: still publishes normal running signals but the
        # simulator injects poison messages on top. Signal params match
        # 'running' so operators can see clean+chaos overlay in sparklines.
        'chaos': StateParams(per_sensor={
            'pressure':    _s(4.0, 0.2, 2.0, 30.0),
            'temperature': _n(55.0, 3.0),
            'vibration':   _n(2.5, 0.4),
            'current':     _n(15.0, 1.0),
        }),
    },
)


# ── 3.2 Industrial Boiler ────────────────────────────────────────────────

_BOILER_SENSORS = [
    SensorDef('flame', 'percent', 0.5),
    SensorDef('feedwater_temp', 'celsius', 1.0),
    SensorDef('steam_pressure', 'bar', 1.0),
    SensorDef('flue_gas_temp', 'celsius', 1.0),
    SensorDef('o2_percent', 'percent', 1.0),
]

_BOILER = MachineProfile(
    id='industrial_boiler',
    display_name='Industrial Boiler',
    icon='mdi-radiator',
    description='Steam boiler — flame, feedwater/flue temps, O2, steam pressure.',
    sensors=_BOILER_SENSORS,
    default_state='steaming',
    states={
        'off': StateParams(per_sensor={
            'flame':          _n(0.0, 0.0),
            'feedwater_temp': _n(25.0, 0.3),
            'steam_pressure': _n(0.0, 0.01),
            'flue_gas_temp':  _n(25.0, 0.3),
            'o2_percent':     _n(20.9, 0.05),
        }),
        # Warming: flame duty ~70% (approximated as noisy 0.7 signal),
        # temps ramp — represented as their midpoint here (state changes
        # per-tick ramping is out of scope for MVP).
        'warming': StateParams(per_sensor={
            'flame':          _n(0.7, 0.15),
            'feedwater_temp': _n(52.0, 8.0),
            'steam_pressure': _n(1.0, 0.4),
            'flue_gas_temp':  _n(100.0, 25.0),
            'o2_percent':     _n(5.0, 1.0),
        }),
        'steaming': StateParams(per_sensor={
            'flame':          _n(0.5, 0.1),
            'feedwater_temp': _n(85.0, 3.0),
            'steam_pressure': _s(8.0, 0.15, 0.5, 60.0),  # 8 + 0.5*sin(60s)
            'flue_gas_temp':  _n(220.0, 15.0),
            'o2_percent':     _n(4.0, 0.5),
        }),
        'blowdown': StateParams(per_sensor={
            'flame':          _n(0.0, 0.0),
            'feedwater_temp': _n(72.0, 8.0),   # midpoint of 85→60
            'steam_pressure': _n(5.5, 1.5),
            'flue_gas_temp':  _n(185.0, 20.0),
            'o2_percent':     _n(20.9, 0.05),
        }),
        'fault': StateParams(per_sensor={
            'flame':          _n(1.0, 0.02),
            'feedwater_temp': _n(95.0, 2.0),
            'steam_pressure': _n(12.0, 0.4),   # over-pressure
            'flue_gas_temp':  _n(320.0, 8.0),  # unsafe
            'o2_percent':     _n(1.0, 0.3),    # rich
        }),
        'chaos': StateParams(per_sensor={
            'flame':          _n(0.5, 0.1),
            'feedwater_temp': _n(85.0, 3.0),
            'steam_pressure': _s(8.0, 0.15, 0.5, 60.0),
            'flue_gas_temp':  _n(220.0, 15.0),
            'o2_percent':     _n(4.0, 0.5),
        }),
    },
)


# ── 3.3 Centrifugal Pump ─────────────────────────────────────────────────

_PUMP_SENSORS = [
    SensorDef('inlet_p', 'bar', 1.0),
    SensorDef('outlet_p', 'bar', 1.0),
    SensorDef('flow_rate', 'lpm', 1.0),
    SensorDef('motor_current', 'a', 1.0),
    SensorDef('vibration', 'mm_s2', 5.0),
]

_PUMP = MachineProfile(
    id='centrifugal_pump',
    display_name='Centrifugal Pump',
    icon='mdi-pump',
    description='Water pump — inlet/outlet pressure, flow, motor current, vibration.',
    sensors=_PUMP_SENSORS,
    default_state='running',
    states={
        'off': StateParams(per_sensor={
            'inlet_p':       _n(1.0, 0.05),
            'outlet_p':      _n(1.0, 0.05),
            'flow_rate':     _n(0.0, 0.05),
            'motor_current': _n(0.3, 0.05),
            'vibration':     _n(0.2, 0.05),
        }),
        'running': StateParams(per_sensor={
            'inlet_p':       _n(1.5, 0.1),
            'outlet_p':      _n(4.5, 0.2),
            'flow_rate':     _n(120.0, 10.0),
            'motor_current': _n(8.0, 0.5),
            'vibration':     _n(1.8, 0.3),
        }),
        'cavitation': StateParams(per_sensor={
            'inlet_p':       _n(0.4, 0.3),
            'outlet_p':      _n(3.5, 0.8),
            'flow_rate':     _n(90.0, 25.0),
            'motor_current': _n(9.5, 1.0),
            'vibration':     _n(5.5, 1.5),
        }),
        'dry_run': StateParams(per_sensor={
            'inlet_p':       _n(0.9, 0.05),
            'outlet_p':      _n(1.1, 0.1),
            'flow_rate':     _n(0.0, 2.0),
            'motor_current': _n(6.0, 0.5),
            'vibration':     _n(4.5, 0.8),
        }),
        'chaos': StateParams(per_sensor={
            'inlet_p':       _n(1.5, 0.1),
            'outlet_p':      _n(4.5, 0.2),
            'flow_rate':     _n(120.0, 10.0),
            'motor_current': _n(8.0, 0.5),
            'vibration':     _n(1.8, 0.3),
        }),
    },
)


# ── 3.4 Conveyor ─────────────────────────────────────────────────────────

_CONVEYOR_SENSORS = [
    SensorDef('speed_rpm', 'rpm', 1.0),
    SensorDef('motor_current', 'a', 1.0),
    SensorDef('belt_tension', 'kn', 1.0),
    SensorDef('vibration', 'mm_s2', 5.0),
    SensorDef('product_count', 'count', 0.2),
]

_CONVEYOR = MachineProfile(
    id='conveyor',
    display_name='Conveyor',
    icon='mdi-package-variant-closed',
    description='Belt conveyor — speed, current, belt tension, vibration, product count.',
    sensors=_CONVEYOR_SENSORS,
    default_state='running',
    states={
        'off': StateParams(per_sensor={
            'speed_rpm':      _n(0.0, 0.5),
            'motor_current':  _n(0.3, 0.05),
            'belt_tension':   _n(2.0, 0.2),
            'vibration':      _n(0.1, 0.05),
            'product_count':  _n(0.0, 0.0),
        }),
        'running': StateParams(per_sensor={
            'speed_rpm':      _n(900.0, 20.0),
            'motor_current':  _n(4.0, 0.5),
            'belt_tension':   _n(3.5, 0.2),
            'vibration':      _n(1.5, 0.3),
            # product_count trickles up; simulator emits fractional counts.
            'product_count':  _n(12.0, 2.0),
        }),
        'jam': StateParams(per_sensor={
            'speed_rpm':      _n(0.0, 0.3),
            'motor_current':  _n(12.0, 0.5),   # motor stall
            'belt_tension':   _n(6.0, 0.4),    # over-tension
            'vibration':      _n(3.5, 0.7),
            'product_count':  _n(0.0, 0.0),
        }),
        'belt_slip': StateParams(per_sensor={
            'speed_rpm':      _n(900.0, 25.0),  # motor rpm normal
            'motor_current':  _n(6.0, 1.0),
            'belt_tension':   _n(1.8, 0.5),
            'vibration':      _n(4.2, 0.9),
            'product_count':  _n(3.0, 2.0),
        }),
        'chaos': StateParams(per_sensor={
            'speed_rpm':      _n(900.0, 20.0),
            'motor_current':  _n(4.0, 0.5),
            'belt_tension':   _n(3.5, 0.2),
            'vibration':      _n(1.5, 0.3),
            'product_count':  _n(12.0, 2.0),
        }),
    },
)


# ── 3.5 CNC Spindle ──────────────────────────────────────────────────────

_CNC_SENSORS = [
    SensorDef('spindle_rpm', 'rpm', 1.0),
    SensorDef('spindle_load', 'percent', 1.0),
    SensorDef('temperature', 'celsius', 1.0),
    SensorDef('vibration_x', 'mm_s2', 10.0),
    SensorDef('vibration_y', 'mm_s2', 10.0),
    SensorDef('vibration_z', 'mm_s2', 10.0),
]

_CNC = MachineProfile(
    id='cnc_spindle',
    display_name='CNC Spindle',
    icon='mdi-cog',
    description='CNC machining spindle — rpm, load, temp, tri-axial vibration.',
    sensors=_CNC_SENSORS,
    default_state='cutting',
    states={
        'off': StateParams(per_sensor={
            'spindle_rpm':   _n(0.0, 0.5),
            'spindle_load':  _n(0.0, 0.1),
            'temperature':   _n(22.0, 1.0),
            'vibration_x':   _n(0.05, 0.02),
            'vibration_y':   _n(0.05, 0.02),
            'vibration_z':   _n(0.05, 0.02),
        }),
        'idle': StateParams(per_sensor={
            'spindle_rpm':   _n(800.0, 20.0),
            'spindle_load':  _n(5.0, 1.0),
            'temperature':   _n(30.0, 2.0),
            'vibration_x':   _n(0.4, 0.1),
            'vibration_y':   _n(0.4, 0.1),
            'vibration_z':   _n(0.4, 0.1),
        }),
        'cutting': StateParams(per_sensor={
            'spindle_rpm':   _s(6000.0, 40.0, 400.0, 15.0),  # 6000 + 400·sin(15s)
            'spindle_load':  _n(55.0, 8.0),
            'temperature':   _n(45.0, 3.0),
            'vibration_x':   _n(1.8, 0.3),
            'vibration_y':   _n(2.1, 0.3),
            'vibration_z':   _n(1.5, 0.3),
        }),
        'chatter': StateParams(per_sensor={
            'spindle_rpm':   _n(6000.0, 200.0),
            'spindle_load':  _n(75.0, 15.0),
            'temperature':   _n(52.0, 4.0),
            'vibration_x':   _n(6.5, 1.2),
            'vibration_y':   _n(8.2, 1.5),
            'vibration_z':   _n(5.0, 1.0),
        }),
        'chaos': StateParams(per_sensor={
            'spindle_rpm':   _s(6000.0, 40.0, 400.0, 15.0),
            'spindle_load':  _n(55.0, 8.0),
            'temperature':   _n(45.0, 3.0),
            'vibration_x':   _n(1.8, 0.3),
            'vibration_y':   _n(2.1, 0.3),
            'vibration_z':   _n(1.5, 0.3),
        }),
    },
)


# ── 3.6 Chiller / HVAC ───────────────────────────────────────────────────

_CHILLER_SENSORS = [
    SensorDef('refrigerant_p', 'bar', 1.0),
    SensorDef('evap_temp', 'celsius', 1.0),
    SensorDef('cond_temp', 'celsius', 1.0),
    SensorDef('compressor_current', 'a', 1.0),
]

_CHILLER = MachineProfile(
    id='chiller_hvac',
    display_name='Chiller / HVAC',
    icon='mdi-snowflake',
    description='Refrigeration chiller — refrigerant pressure, evap/cond temps, current.',
    sensors=_CHILLER_SENSORS,
    default_state='cooling',
    states={
        'off': StateParams(per_sensor={
            'refrigerant_p':      _n(5.0, 0.1),
            'evap_temp':          _n(25.0, 1.0),
            'cond_temp':          _n(25.0, 1.0),
            'compressor_current': _n(0.0, 0.05),
        }),
        'cooling': StateParams(per_sensor={
            'refrigerant_p':      _n(8.5, 0.3),
            'evap_temp':          _n(-2.0, 1.0),
            'cond_temp':          _n(42.0, 2.0),
            'compressor_current': _n(14.0, 0.5),
        }),
        'defrost': StateParams(per_sensor={
            'refrigerant_p':      _n(6.0, 0.2),
            'evap_temp':          _n(10.0, 2.0),
            'cond_temp':          _n(30.0, 2.0),
            'compressor_current': _n(3.0, 0.3),
        }),
        'fault': StateParams(per_sensor={
            'refrigerant_p':      _n(12.0, 0.2),
            'evap_temp':          _n(15.0, 0.5),   # no cooling
            'cond_temp':          _n(65.0, 1.0),
            'compressor_current': _n(20.0, 0.5),
        }),
        'chaos': StateParams(per_sensor={
            'refrigerant_p':      _n(8.5, 0.3),
            'evap_temp':          _n(-2.0, 1.0),
            'cond_temp':          _n(42.0, 2.0),
            'compressor_current': _n(14.0, 0.5),
        }),
    },
)


# ── 3.7 3-axis Accelerometer (Phase H) ────────────────────────────────────

_ACCEL_SENSORS = [
    SensorDef('accel', 'g', 100.0, channels=['x', 'y', 'z']),
]

_ACCEL = MachineProfile(
    id='accelerometer_3axis',
    display_name='3-axis Accelerometer',
    icon='mdi-axis-arrow',
    description='IMU accelerometer publishing {"x","y","z"} on ONE topic.',
    sensors=_ACCEL_SENSORS,
    default_state='still',
    states={
        # "Off" — sensor unpowered / not publishing. Silent (no MQTT publish
        # at all — QA H polish #1). Compare the compressor's 'maintenance'
        # state which uses the same idiom.
        'off': _silent(_ACCEL_SENSORS),
        # "Still" — resting flat: gravity on Z, near-zero on X/Y.
        'still': StateParams(per_sensor={
            'accel.x': _n(0.0, 0.02),
            'accel.y': _n(0.0, 0.02),
            'accel.z': _n(9.8, 0.03),
        }),
        # "Walking" — coupled sinusoidal on X/Y ~2 Hz, steady Z.
        'walking': StateParams(per_sensor={
            'accel.x': _s(0.0, 0.05, 1.5, 0.5),  # 2 Hz stride on x
            'accel.y': _s(0.0, 0.05, 1.0, 0.5),
            'accel.z': _n(9.8, 0.4),
        }),
        # "Impact" — spike on one axis on top of moderate noise.
        'impact': StateParams(per_sensor={
            'accel.x': _n(0.0, 4.0),   # wide spread simulates spike
            'accel.y': _n(0.0, 0.5),
            'accel.z': _n(9.8, 1.0),
        }),
        # Chaos overlays poison messages onto the still baseline.
        'chaos': StateParams(per_sensor={
            'accel.x': _n(0.0, 0.02),
            'accel.y': _n(0.0, 0.02),
            'accel.z': _n(9.8, 0.03),
        }),
    },
)


# ── 3.8 3-axis Gyroscope (Phase H) ────────────────────────────────────────

_GYRO_SENSORS = [
    SensorDef('gyro', 'dps', 100.0, channels=['x', 'y', 'z']),
]

_GYRO = MachineProfile(
    id='gyroscope_3axis',
    display_name='3-axis Gyroscope',
    icon='mdi-rotate-3d-variant',
    description='IMU gyroscope publishing {"x","y","z"} on ONE topic.',
    sensors=_GYRO_SENSORS,
    default_state='still',
    states={
        # "Off" — sensor unpowered / not publishing. Silent (QA H polish #1).
        'off': _silent(_GYRO_SENSORS),
        'still': StateParams(per_sensor={
            'gyro.x': _n(0.0, 0.5),
            'gyro.y': _n(0.0, 0.5),
            'gyro.z': _n(0.0, 0.5),
        }),
        # Sustained rotation about y — sinusoidal on y, small on others.
        'rotating_y': StateParams(per_sensor={
            'gyro.x': _n(0.0, 1.5),
            'gyro.y': _s(45.0, 1.0, 15.0, 2.0),   # 45 dps mean, 2s wobble
            'gyro.z': _n(0.0, 1.5),
        }),
        # Tumbling — all three axes moving.
        'tumbling': StateParams(per_sensor={
            'gyro.x': _s(0.0, 8.0, 60.0, 1.5),
            'gyro.y': _s(0.0, 8.0, 80.0, 1.2),
            'gyro.z': _s(0.0, 8.0, 40.0, 1.8),
        }),
        'chaos': StateParams(per_sensor={
            'gyro.x': _n(0.0, 0.5),
            'gyro.y': _n(0.0, 0.5),
            'gyro.z': _n(0.0, 0.5),
        }),
    },
)


# ── 3.9 6-axis Industrial Robot (2026-09-25) ─────────────────────────────
# Grounded in real PdM literature (see references in the plan discussion).
# Failure-mode ranking that shapes this profile:
#   1. Joint failures — harmonic-drive gear-tooth wear, gear backlash,
#      flexspline breakage (highest-frequency mechanical failure in
#      multi-axis robots — arxiv 2402.02980; PHM Society harmonic-drive
#      overview).
#   2. Servo motor bearing faults (~40% of servo failures — rbtx.com).
#   3. Grease breakdown in reducers (3k–10k hr cycle) → gearbox temp.
#   4. Payload overload — vibration + current + temp all rise together.
#
# Sensor placement mirrors the standard reference approach: tri-axial
# accelerometer at the wrist (end-effector, captures cumulative arm
# vibration) + tri-axial at the shoulder joint housing (biggest gearbox,
# earliest fault signature) + servo current on joint 2 (FANUC ZDT's
# "torque curves on specific axes" predictor), plus gearbox temp
# (grease breakdown) and per-cycle time (backlash / servo drift).

_ROBOT_6AXIS_SENSORS = [
    # End-effector tri-axial accelerometer — captures cumulative
    # vibration from every joint downstream of the wrist.
    SensorDef('wrist_accel', 'mm_s2', 100.0, channels=['x', 'y', 'z']),
    # Shoulder-joint (joint 2) housing tri-axial — largest gearbox and
    # highest torque, so bearing/gear-tooth faults show up here first.
    SensorDef('joint2_accel', 'mm_s2', 100.0, channels=['x', 'y', 'z']),
    # Joint 2 servo current — MCSA + FANUC-ZDT-style torque-curve source.
    SensorDef('joint2_current', 'a', 10.0),
    # Joint 2 gearbox housing temperature — grease breakdown detector.
    SensorDef('joint2_temp', 'celsius', 1.0),
    # Per-cycle path duration — indirect signal for backlash increase
    # and servo control-loop degradation (both stretch cycle time).
    SensorDef('cycle_time', 'ms', 0.5),
]

_ROBOT_6AXIS = MachineProfile(
    id='robot_6axis',
    display_name='6-axis Industrial Robot',
    icon='mdi-robot-industrial',
    description=(
        'Articulated arm — tri-axial accel on wrist + shoulder joint '
        'housing, servo current, gearbox temp, per-cycle time. Detects '
        'harmonic-drive wear, bearing faults, and payload overload.'
    ),
    sensors=_ROBOT_6AXIS_SENSORS,
    default_state='running',
    states={
        # ── Off ── controller powered down.
        'off': StateParams(per_sensor={
            'wrist_accel.x':   _n(0.0, 0.02),
            'wrist_accel.y':   _n(0.0, 0.02),
            'wrist_accel.z':   _n(0.0, 0.02),
            'joint2_accel.x':  _n(0.0, 0.02),
            'joint2_accel.y':  _n(0.0, 0.02),
            'joint2_accel.z':  _n(0.0, 0.02),
            'joint2_current':  _n(0.3, 0.05),   # holding-torque idle
            'joint2_temp':     _n(22.0, 0.5),   # ambient
            'cycle_time':      _n(0.0, 0.0),    # no motion
        }),
        # ── Running (default) ── normal payload, healthy joints.
        # Cyclic torque pattern in current (12 s cycle) is the operator's
        # "healthy fingerprint" — sinusoidal amp = 1.5 A.
        'running': StateParams(per_sensor={
            'wrist_accel.x':   _n(0.8, 0.15),
            'wrist_accel.y':   _n(0.8, 0.15),
            'wrist_accel.z':   _n(1.0, 0.2),
            'joint2_accel.x':  _n(1.2, 0.2),
            'joint2_accel.y':  _n(1.2, 0.2),
            'joint2_accel.z':  _n(1.5, 0.25),
            'joint2_current':  _s(6.0, 0.5, 1.5, 12.0),
            'joint2_temp':     _n(45.0, 2.0),
            'cycle_time':      _n(3000.0, 40.0),  # 3.0 s per cycle
        }),
        # ── Bearing wear ── developed servo-motor bearing fault on
        # joint 2. Envelope-spectrum tone at BPFO shows as elevated
        # vibration mean + noise; current gains a slight ripple from
        # torque-modulation as the bearing races meet the defect.
        'bearing_wear': StateParams(per_sensor={
            'wrist_accel.x':   _n(2.5, 0.5),
            'wrist_accel.y':   _n(2.5, 0.5),
            'wrist_accel.z':   _n(3.0, 0.6),
            # Joint 2 is the source — much stronger signature here.
            'joint2_accel.x':  _s(5.5, 0.9, 2.0, 0.15),  # ~6.7 Hz BPFO tone
            'joint2_accel.y':  _s(5.5, 0.9, 2.0, 0.15),
            'joint2_accel.z':  _s(6.5, 1.0, 2.5, 0.15),
            'joint2_current':  _s(6.8, 0.7, 1.8, 12.0),   # slight ripple
            'joint2_temp':     _n(50.0, 2.5),             # small rise
            'cycle_time':      _n(3020.0, 45.0),          # marginal
        }),
        # ── Harmonic-drive wear ── flexspline gear-tooth wear on joint 2.
        # Vibration is spikier (higher std → higher kurtosis surrogate);
        # current picks up a gear-mesh frequency component. Temperature
        # climbs faster because grease film breaks down at the wear site.
        'harmonic_drive_wear': StateParams(per_sensor={
            'wrist_accel.x':   _n(3.5, 1.2),
            'wrist_accel.y':   _n(3.5, 1.2),
            'wrist_accel.z':   _n(4.0, 1.4),
            'joint2_accel.x':  _s(7.5, 2.0, 3.5, 0.05),   # 20 Hz gearmesh
            'joint2_accel.y':  _s(7.5, 2.0, 3.5, 0.05),
            'joint2_accel.z':  _s(9.0, 2.4, 4.0, 0.05),
            'joint2_current':  _s(7.2, 0.9, 2.5, 12.0),
            'joint2_temp':     _n(62.0, 3.0),             # climbing
            'cycle_time':      _n(3050.0, 60.0),          # small stretch
        }),
        # ── Overload ── payload above rated. Current jumps ~40%, all
        # vibration and temp rise together, cycle time stretches as the
        # servo loop struggles to keep path.
        'overload': StateParams(per_sensor={
            'wrist_accel.x':   _n(3.0, 0.6),
            'wrist_accel.y':   _n(3.0, 0.6),
            'wrist_accel.z':   _n(3.5, 0.7),
            'joint2_accel.x':  _n(4.5, 0.8),
            'joint2_accel.y':  _n(4.5, 0.8),
            'joint2_accel.z':  _n(5.2, 0.9),
            'joint2_current':  _s(8.5, 0.8, 2.5, 12.0),   # +40% mean
            'joint2_temp':     _n(72.0, 3.5),
            'cycle_time':      _n(3200.0, 80.0),          # +200ms stretch
        }),
        # ── Chaos ── overlaid poison-message injection on running signals.
        'chaos': StateParams(per_sensor={
            'wrist_accel.x':   _n(0.8, 0.15),
            'wrist_accel.y':   _n(0.8, 0.15),
            'wrist_accel.z':   _n(1.0, 0.2),
            'joint2_accel.x':  _n(1.2, 0.2),
            'joint2_accel.y':  _n(1.2, 0.2),
            'joint2_accel.z':  _n(1.5, 0.25),
            'joint2_current':  _s(6.0, 0.5, 1.5, 12.0),
            'joint2_temp':     _n(45.0, 2.0),
            'cycle_time':      _n(3000.0, 40.0),
        }),
    },
)


# ── Registry ─────────────────────────────────────────────────────────────

_PROFILES: Dict[str, MachineProfile] = {
    p.id: p for p in [
        _AIR_COMPRESSOR,
        _BOILER,
        _PUMP,
        _CONVEYOR,
        _CNC,
        _CHILLER,
        _ACCEL,
        _GYRO,
        _ROBOT_6AXIS,
    ]
}


def get_all_profiles() -> List[MachineProfile]:
    """List every profile in the catalog. Ordered by insertion above."""
    return list(_PROFILES.values())


def get_profile(profile_id: str) -> Optional[MachineProfile]:
    return _PROFILES.get(profile_id)
