import cv2

def crop(frame, box):
    x1,y1,x2,y2 = map(int, box)
    return frame[y1:y2, x1:x2]
