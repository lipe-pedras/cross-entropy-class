import cv2

# Read the image
image = cv2.imread('Cat03.jpg')

# Resize to 32x32 pixels using INTER_NEAREST to preserve pixel information
resized_image = cv2.resize(image, (32, 32), interpolation=cv2.INTER_NEAREST)

# Save the resized image
cv2.imwrite('Cat03_32x32.jpg', resized_image)

print("Image resized to 32x32 pixels and saved as 'Cat03_32x32.jpg'")
