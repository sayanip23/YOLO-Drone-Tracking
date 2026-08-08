import time
from pymavlink import mavutil
PORT = "/dev/ttyUSB0"
BAUD = 57600
master = mavutil.mavlink_connection(
    PORT,
    baud=BAUD,
    source_system=255
)
print("Waiting for heartbeat...")
master.wait_heartbeat()
print("Connected")
print("System:", master.target_system)
def zoom(value):
    master.mav.command_long_send(
        master.target_system,
        0,
        mavutil.mavlink.MAV_CMD_SET_CAMERA_ZOOM,
        0,
        # param1: continuous zoom
        1,
        # param2:
        # +1 = zoom in
        # -1 = zoom out
        #  0 = stop
        value,
        # param3: target camera
        0,
        0,
        0,
        0,
        0
    )
print("ZOOMING IN")
zoom(1)
time.sleep(2)
print("STOP")
zoom(0)
time.sleep(2)
print("ZOOMING OUT")
zoom(-1)
time.sleep(2)
print("STOP")
zoom(0)
master.close()
print("Finished")
