def generate_feedback(hand_area, aperture, tool_speed, contact):
    msgs = []

    if hand_area < 0.002:
        msgs.append("Hand is closing")
    elif hand_area > 0.01:
        msgs.append("Hand is opening")

    if aperture < 0.03:
        msgs.append("Precision grasp")
    elif aperture > 0.07:
        msgs.append("Power grasp")

    if tool_speed > 0.5:
        msgs.append("Tool moving fast")
    elif tool_speed < 0.05:
        msgs.append("Tool stable")

    if contact:
        msgs.append("Tool in contact")

    return msgs
