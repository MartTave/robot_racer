import array
import fcntl
import os
import select
import struct
import threading
import traceback
from typing import Callable, Optional

# Linux joystick interface, see linux/joystick.h and linux/input-event-codes.h
EVENT_FORMAT = "IhBB"  # time (ms), value, type, number
EVENT_SIZE = struct.calcsize(EVENT_FORMAT)
EVENT_BUTTON = 0x01
JSIOCGBUTTONS = 0x80016A12  # get the number of buttons
JSIOCGBTNMAP = 0x84006A34  # get the code of each button
BUTTON_MAP_SIZE = 512
BTN_X = 0x133

RECONNECT_PERIOD = 1.0  # seconds


class Gamepad:
    """
    Listens to the X button of the gamepad, in a background thread.

    Waits for the gamepad if it is not connected, and reconnects if it is
    unplugged.
    """

    def __init__(
        self,
        on_x_pressed: Callable[[], None],
        on_disconnected: Callable[[], None],
        device: str = "/dev/input/js0",
    ) -> None:
        """
        Args:
            on_x_pressed: called each time X is pressed, from the thread of the
                gamepad.
            on_disconnected: called when a connected gamepad is lost, or if the
                listening fails. With a wireless gamepad, only unplugging the
                USB receiver is noticed.
            device: joystick device of the gamepad.
        """
        self.on_x_pressed = on_x_pressed
        self.on_disconnected = on_disconnected
        self.device = device
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def _run(self) -> None:
        last_error: Optional[str] = None
        try:
            while not self.stop_event.is_set():
                try:
                    fd = os.open(self.device, os.O_RDONLY)
                except OSError as error:
                    if str(error) != last_error:  # print it only once
                        print(f"Waiting for the gamepad: {error}", flush=True)
                        last_error = str(error)
                    self.stop_event.wait(RECONNECT_PERIOD)
                    continue

                last_error = None
                try:
                    self._listen(fd)
                except OSError as error:
                    print(f"Gamepad disconnected: {error}", flush=True)
                    self.on_disconnected()
                finally:
                    os.close(fd)
        except Exception:
            # The X button no longer works: don't let the car drive without it
            traceback.print_exc()
            self.on_disconnected()

    def _listen(self, fd: int) -> None:
        """Process the events until stop(). Raises OSError if unplugged."""
        x_number = self._find_x_button(fd)
        print("Gamepad connected: press X to stop / start the motors", flush=True)

        while not self.stop_event.is_set():
            readable, _, _ = select.select([fd], [], [], 0.5)
            if not readable:
                continue

            data = os.read(fd, EVENT_SIZE)
            if len(data) < EVENT_SIZE:
                raise OSError("no more data")
            _, value, event_type, number = struct.unpack(EVENT_FORMAT, data)
            # The events that give the initial state have another type
            if event_type == EVENT_BUTTON and number == x_number and value == 1:
                self.on_x_pressed()

    @staticmethod
    def _find_x_button(fd: int) -> int:
        """Number of the X button, which depends on the gamepad."""
        count = array.array("B", [0])
        fcntl.ioctl(fd, JSIOCGBUTTONS, count)
        codes = array.array("H", [0] * BUTTON_MAP_SIZE)
        fcntl.ioctl(fd, JSIOCGBTNMAP, codes)

        buttons = list(codes[:count[0]])
        if BTN_X not in buttons:
            raise RuntimeError(
                f"The gamepad has no X button, only {[hex(code) for code in buttons]}"
            )
        return buttons.index(BTN_X)
