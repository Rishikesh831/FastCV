from fastapi import FastAPI, File, UploadFile
import cv2
import numpy as np
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Certificate Verification API",
    description="Checks if a certificate has the yellow logo at bottom-right",
    version="1.0"
)

def detect_yellow_logo_from_array(
    img_array,
    hsv_lower=(18, 70, 120),
    hsv_upper=(35, 255, 255),
    min_area=200,
    region_pct=(0.6, 1.0, 0.6, 1.0)
):
    """Detects yellow logo in bottom-right region of image."""
    h, w = img_array.shape[:2]
    x1, x2 = int(region_pct[0]*w), int(region_pct[1]*w)
    y1, y2 = int(region_pct[2]*h), int(region_pct[3]*h)

    crop = img_array[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, wc, hc = cv2.boundingRect(cnt)
        detections.append({"area": float(area), "bbox": [x1+x, y1+y, wc, hc]})

    return {"verified": len(detections) > 0, "detections": detections}


@app.get("/")
def root():
    """Root endpoint for sanity check."""
    return {"message": "Certificate Verification API is running 🎉"}


@app.get("/health")
def health_check():
    """Health check endpoint (useful for Render)."""
    return {"status": "healthy"}


@app.post("/check")
async def check_cert(file: UploadFile = File(...)):
    """Upload an image, returns verification result."""
    try:
        data = await file.read()
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "Invalid image"}
        result = detect_yellow_logo_from_array(img)
        logger.info(f"Verification result: {result}")
        return result
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        return {"error": str(e)}
