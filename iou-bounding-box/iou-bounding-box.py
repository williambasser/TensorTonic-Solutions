def iou(box_a: list[float], box_b: list[float]) -> float:
    """
    Returns IoU as a float.
    """
    # First find intersection
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    area_intersection = max((inter_x2 - inter_x1, 0)) * max((inter_y2 - inter_y1),0)

    # Now find the union area
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    area_union = area_a + area_b - area_intersection
    if area_union == 0:
        return 0

    return area_intersection/area_union
