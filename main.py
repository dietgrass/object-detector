from ultralytics import YOLO
import cv2
import time

model = YOLO("yolo26n.pt")


cap = cv2.VideoCapture(0)

while True:
    start_time = time.time()
    ret,frame = cap.read()

    
    result = model(frame, conf=0.60)[0]

    newFrame = result.plot()

    end_time = time.time()
    elapsed_time = end_time - start_time

    fps = 1 / elapsed_time

    cv2.putText(newFrame, "FPS: " + str(round(fps)), (10,30),cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)

    text_width = cv2.getTextSize("Objects: 5", cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0][0]
    x = frame.shape[1] - text_width - 10

    cv2.putText(newFrame, "Objects: " + str(len(result.boxes.cls)), (x,30),cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)


    cv2.imshow("Camera", newFrame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


      
cap.release()
cv2.destroyAllWindows()