import cv2 as cv
import numpy as np


path1 ='Resources\haarcascade_russian_plate_number.xml'

nplateCascade=cv.CascadeClassifier(path1)

frameWidth=640
frameHeight=480
cap=cv.VideoCapture(0)
cap.set(3,frameWidth)
cap.set(4,frameHeight)
cap.set(10,130)

count =0


while True:
    success, img =cap.read()
    img= cv.flip(img, 1)

    imgGray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    nplate=nplateCascade.detectMultiScale(imgGray,1.1,4)

    for (x,y,w,h) in nplate:
        area=w*h
        if area>500:
            cv.rectangle(img,(x,y),(x+w,y+w),(255,0,255),2)
            cv.putText(img,"Number Plate",(x,y-5),cv.FONT_HERSHEY_COMPLEX,1,(255,0,0),2)
        imgRoi=img[y:y+h,x:x+w]
        cv.imshow("ROI",imgRoi)




    cv.imshow("Video",img)
    if cv.waitKey(1) & 0xFF == ord('s'):
        cv.imwrite("Resources/Scanned/NoPlate_"+str(count)+".jpg",imgRoi)
        cv.rectangle(img,(0,200),(640,300),(0,255,0),cv.FILLED)
        cv.putText(img,"Scan Saved",(150,265),cv.FONT_HERSHEY_COMPLEX,2,(0,0,255),2)
        cv.imshow("Video",img)
        cv.waitKey(500)
        count +=1
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
        # break