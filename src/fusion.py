def fuse(anomaly, weapons):
    if weapons and anomaly > 0.01:
        return "HIGH ALERT"
    if weapons:
        return "WEAPON DETECTED"
    if anomaly > 0.01:
        return "ANOMALY"
    return None
