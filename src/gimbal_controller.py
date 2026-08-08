import time
from pymavlink import mavutil

class GimbalController:
    def __init__(self, port, baud):
        self.master = mavutil.mavlink_connection(
            port,
            baud=int(baud),
            source_system=255,
        )
        self.zoom_percent = 0
        self.zoom_step = 20

        self.master.wait_heartbeat()

        self.master.mav.request_data_stream_send(
            self.master.target_system,
            0,
            mavutil.mavlink.MAV_DATA_STREAM_ALL,
            10,
            1,
        )

        self.master.mav.command_long_send(
            self.master.target_system,
            1,
            mavutil.mavlink.MAV_CMD_DO_MOUNT_CONFIGURE,
            1,
            mavutil.mavlink.MAV_MOUNT_MODE_MAVLINK_TARGETING,
            0,
            0,
            0,
            0,
            0,
            0,
        )

        self.BASE_HORIZONTAL_FOV = 50.0
        self.BASE_VERTICAL_FOV = 38.0

        self.track_p = 1.2
        self.track_d = 0.2
        self.deadband = 0.5

        self.max_yaw_rate = 10.0
        self.max_pitch_rate = 10.0

        self.current_pitch = 0
        self.current_yaw = 0

        self.last_deg_offset_x = 0.0
        self.last_deg_offset_y = 0.0

        self.last_time = time.time()
        self.last_send_time = time.time()

        self.send_rate = 0.066
        self.first_update = True

    def update(self, box, frame_shape):
        x1, y1, x2, y2 = box
        frame_h, frame_w = frame_shape[:2]
        center_x = frame_w // 2
        center_y = frame_h // 2
        target_cx = (x1 + x2) / 2.0
        target_cy = (y1 + y2) / 2.0

        current_time = time.time()

        if self.first_update:
            dt = 0.033
        else:
            dt = current_time - self.last_time

    # Prevent abnormal timing jumps
            dt = max(0.01, min(dt, 0.1))

        self.last_time = current_time

        deg_offset_x = (
            (target_cx - center_x) / frame_w
        ) * self.BASE_HORIZONTAL_FOV

        deg_offset_y = (
            (target_cy - center_y) / frame_h
        ) * self.BASE_VERTICAL_FOV

        if abs(deg_offset_x) < self.deadband:
            deg_offset_x = 0.0

        if abs(deg_offset_y) < self.deadband:
            deg_offset_y = 0.0

        if self.first_update:
            diff_x = 0.0
            diff_y = 0.0
            self.first_update = False

        else:
            diff_x = (
                deg_offset_x - self.last_deg_offset_x
                    ) / dt

            diff_y = (
                deg_offset_y - self.last_deg_offset_y
            ) / dt

        vel_x = (
            deg_offset_x * self.track_p
            + diff_x * self.track_d
        )

        vel_y = (
            deg_offset_y * self.track_p
            + diff_y * self.track_d
        )

        vel_x = max(
            -self.max_yaw_rate,
            min(self.max_yaw_rate, vel_x),
        )

        vel_y = max(
            -self.max_pitch_rate,
            min(self.max_pitch_rate, vel_y),
        )

        yaw_step = vel_x * dt
        pitch_step = -vel_y * dt

        self.current_yaw += yaw_step
        self.current_pitch += pitch_step

        self.current_yaw = max(
            -160,
            min(160, self.current_yaw),
        )

        self.current_pitch = max(
            -90,
            min(25, self.current_pitch),
        )

        self.last_deg_offset_x = deg_offset_x
        self.last_deg_offset_y = deg_offset_y

        if current_time - self.last_send_time >= self.send_rate:

            self.master.mav.command_long_send(
                self.master.target_system,
                1,
                mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
                1,
                self.current_pitch,
                self.current_yaw,
                float("nan"),
                float("nan"),
                0,
                0,
                0,
            )

            self.last_send_time = current_time
    
    def set_zoom(self, zoom_percent):
    # Keep zoom between 0 and 100
        zoom_percent = max(0, min(100, zoom_percent))

        print(f"Setting zoom to {zoom_percent}%")

        self.master.mav.command_long_send(
            self.master.target_system,
            0,
            mavutil.mavlink.MAV_CMD_SET_CAMERA_ZOOM,
            0,

            2,              # RANGE / absolute zoom mode
            zoom_percent,   # 0 - 100 %

            0,
            0,
            0,
            0,
            0
        )

        self.zoom_percent = zoom_percent

    def zoom_in(self):
        new_zoom = self.zoom_percent + self.zoom_step
        self.set_zoom(new_zoom)


    def zoom_out(self):
        new_zoom = self.zoom_percent - self.zoom_step
        self.set_zoom(new_zoom)

    def close(self):
        self.master.close()
