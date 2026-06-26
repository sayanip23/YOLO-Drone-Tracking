def get_label(manager,
              obj_id,
              label):

    if manager.is_target(obj_id):

        return (
            f"{label} "
            f"Target {manager.get_target_number(obj_id)}"
        )

    return f"{label} ID:{obj_id}"