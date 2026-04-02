import os
import cv2
import numpy as np
import pydicom


def _try_load_pil(path: str):
    from PIL import Image
    with Image.open(path) as pil_img:
        pil_img = pil_img.convert('L')
        return np.array(pil_img)


def _try_load_opencv(path: str):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Try raw bytes decode
        data = np.fromfile(path, dtype=np.uint8)
        if data.size > 0:
            img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return img


def _try_load_dicom(path: str):
    dc = pydicom.dcmread(path, force=True)
    if hasattr(dc, 'pixel_array'):
        return dc.pixel_array
    return None


def load_image(path: str):
    """Load DICOM or image formats into a NumPy array."""
    path_lower = path.lower()
    # Try DICOM first for .dcm and unknown types
    if path_lower.endswith('.dcm') or path_lower.endswith('.dicom'):
        try:
            img = _try_load_dicom(path)
            if img is not None:
                return img
        except Exception as exc:
            raise ValueError(f"Could not load DICOM image: {path}. {exc}") from exc

    # Try OpenCV
    img = _try_load_opencv(path)
    if img is not None:
        return img

    # Try PIL
    try:
        img = _try_load_pil(path)
        if img is not None:
            return img
    except Exception:
        pass

    # Last try forced DICOM from non-.dcm
    try:
        img = _try_load_dicom(path)
        if img is not None:
            return img
    except Exception:
        pass

    raise ValueError(
        f"Could not load image file: {path}. Ensure it is a valid JPEG/PNG/DICOM file. "
        f"Detected extension: {os.path.splitext(path)[1]}."
    )


def preprocess_image(img: np.ndarray, target_size=(224, 224)):
    """Clean, denoise, resize, and normalize image."""
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(img, (5, 5), 0)
    resized = cv2.resize(denoised, target_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


def augment_image(img: np.ndarray):
    """Return a list of augmented images for simple augmentation."""
    out = [img]
    out.append(np.flip(img, axis=1))
    out.append(np.rot90(img, k=1))
    out.append(np.rot90(img, k=2))
    return np.stack(out, axis=0)
