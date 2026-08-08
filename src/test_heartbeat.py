from pymavlink import mavutil

master = mavutil.mavlink_connection("/dev/ttyUSB0", baud=57600)

print("Waiting for heartbeat...")
master.wait_heartbeat()
print("Heartbeat received!")

pitch = 0   # degrees, positive = up, negative = down
yaw = 0     # degrees, positive = right, negative = left

master.mav.command_long_send(
    master.target_system,
    master.target_component,
    mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
    0,              # confirmation
    pitch,
    yaw,
    float("nan"),   # pitch rate (unused)
    float("nan"),   # yaw rate (unused)
    0,              # gimbal manager flags
    0,              # empty
    0               # gimbal device id (0 = default/primary gimbal)
)

ack = master.recv_match(type="COMMAND_ACK", blocking=True, timeout=2)
print("ACK:", ack)
