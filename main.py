from ultralytics import YOLO
import cv2

model = YOLO("yolo26n.pt")


#result.show()

cap = cv2.VideoCapture(0)

while True:
    ret,frame = cap.read()
    
    result = model(frame, conf=0.60)[0]

    newFrame = result.plot()

    cv2.imshow("Camera", newFrame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()