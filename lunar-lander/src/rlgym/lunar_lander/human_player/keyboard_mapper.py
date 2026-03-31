import numpy as np
from rlgym_debugger.api.human_player import DeviceInterface

from keyboard import is_pressed

FIRE_MAIN = "w"
FIRE_RIGHT = "d"
FIRE_LEFT = "a"


class KeyboardMapper(DeviceInterface[np.ndarray]):
    def get_output(self) -> np.ndarray:
        _m_power = float(is_pressed(FIRE_MAIN))
        _l_power = float(is_pressed(FIRE_RIGHT)) - float(is_pressed(FIRE_LEFT))

        return np.asarray([_m_power, _l_power])
