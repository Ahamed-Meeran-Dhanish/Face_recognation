import cv2
import os

# Use OpenCV's reliable built-in path for the Haar cascade
harr_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
directory = "datasets"
sub_directory = "Elon Musk"

path = os.path.join(directory, sub_directory)

if not os.path.isdir(path):
    os.makedirs(path)

# Print the EXACT location on your hard drive so you know where to look
print(f"--- IMPORTANT: Saving images to exactly this folder: {os.path.abspath(path)} ---")

(width, height) = (130, 100)

face_cascade = cv2.CascadeClassifier(harr_file)

image = cv2.VideoCapture(0)
count = 1

while count < 51:
    # Print the current count just so you know the loop is running
    print(f"Looking for face... (Count: {count})")
    
    ret, img = image.read()
    if not ret:
        print("Camera failed to grab frame.")
        break
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 4)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        face = gray[y:y + h, x:x + w]
        face_resize = cv2.resize(face, (width, height))
        
        # FIX: Let os.path.join handle the slashes safely
        file_name = os.path.join(path, f"{count}.png")
        
        # FIX: Check if imwrite actually worked
        success = cv2.imwrite(file_name, face_resize)
        
        if success:
            print(f"SUCCESS: Face image {count}/50 saved at {file_name}")
            count += 1
        else:
            print(f"ERROR: OpenCV silently failed to save at {file_name}!")
    
    cv2.imshow("OpenCv", img)
    key = cv2.waitKey(10)
    
    if key == 27:
        break

image.release()
cv2.destroyAllWindows()