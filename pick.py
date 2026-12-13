import cv2
img = cv2.imread("fruits.jpg")
def click(e, x, y, f, p):
    if e == cv2.EVENT_LBUTTONDOWN:
        print(x, y)
cv2.namedWindow("pick", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("pick", click)
cv2.imshow("pick", img)
cv2.waitKey(0)