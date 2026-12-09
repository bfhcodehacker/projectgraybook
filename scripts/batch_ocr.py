import logging
import subprocess
from pathlib import Path
import cv2
import numpy as np


def setup_logger(log_path: Path) -> logging.Logger:
    """Configures logging to both a file and the console."""
    logger = logging.getLogger("BatchOCR")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def preprocess_image(
    input_path: Path,
    scale_factor: float = 4.0,
    use_adaptive: bool = True,
) -> np.ndarray:
    """
    Converts a scanned image into high-contrast black & white for Tesseract.
    """
    # 1. Load image preserving alpha channel if present
    img = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {input_path}")

    # 2. Flatten transparent PNGs onto a solid white background
    if len(img.shape) == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3] / 255.0
        bgr = img[:, :, :3]
        white_bg = np.ones_like(bgr, dtype=np.uint8) * 255
        img = (bgr * alpha[:, :, None] + white_bg * (1 - alpha[:, :, None])).astype(np.uint8)

    # 3. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    # 4. Upscale image (helps Tesseract read small or low-DPI fonts)
    if scale_factor > 1.0:
        gray = cv2.resize(
            gray,
            None,
            fx=scale_factor,
            fy=scale_factor,
            interpolation=cv2.INTER_CUBIC,
        )

    # 5. Light median blur to strip salt-and-pepper scanner speckle
    denoised = cv2.medianBlur(gray, 3)

    # 6. Binarize to pure black (#000000) and white (#FFFFFF)
    if use_adaptive:
        binary = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=71,  # Must be an odd number; increase for larger fonts
            C=11,          # Constant subtracted from mean; higher = cleaner background
        )
    else:
        _, binary = cv2.threshold(
            denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    # 7. Ensure dark text on a white background (invert if background is dark)
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # 8. Add a 20px white padding border so Tesseract doesn't drop edge characters
    padded = cv2.copyMakeBorder(
        binary, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255
    )

    return padded


def run_tesseract_with_logging(
    image_array: np.ndarray,
    lang: str = "eng",
    psm: int = 6,
    oem: int = 3,
    tessdata_dir: str | None = None,
) -> tuple[str, str]:
    """
    Runs Tesseract via subprocess so both extracted text (stdout)
    and Tesseract diagnostic messages/warnings (stderr) are captured.
    """
    # Encode image in memory as PNG bytes to pipe into Tesseract stdin
    success, encoded_img = cv2.imencode(".png", image_array)
    if not success:
        raise RuntimeError("Failed to encode preprocessed image to PNG buffer.")

    cmd = ["tesseract", "stdin", "stdout", "-l", lang, "--psm", str(psm), "--oem", str(oem)]
    if tessdata_dir:
        cmd.extend(["--tessdata-dir", tessdata_dir])

    result = subprocess.run(
        cmd,
        input=encoded_img.tobytes(),
        capture_output=True,
    )

    extracted_text = result.stdout.decode("utf-8", errors="replace")
    tesseract_logs = result.stderr.decode("utf-8", errors="replace").strip()

    if result.returncode != 0:
        raise RuntimeError(f"Tesseract exited with code {result.returncode}: {tesseract_logs}")

    return extracted_text, tesseract_logs


def batch_process_directory(
    input_dir: str,
    output_dir: str | None = None,
    log_file: str = "ocr_batch.log",
    save_cleaned_images: bool = False,
    scale_factor: float = 4.0,
    use_adaptive: bool = True,
    tessdata_dir: str | None = None,
) -> None:
    """
    Processes all PNG files in input_dir, writing matching .txt files
    and logging progress + Tesseract output to log_file.
    """
    in_path = Path(input_dir)
    out_path = Path(output_dir) if output_dir else in_path
    out_path.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(out_path / log_file)

    # Sort files so vol1-001.png, vol1-002.png, ... run in exact page order
    png_files = sorted(in_path.glob("*.png"))
    if not png_files:
        logger.warning(f"No PNG files found in {in_path.resolve()}")
        return

    logger.info(f"Starting batch OCR on {len(png_files)} PNG files in '{in_path.resolve()}'")

    for png_file in png_files:
        txt_file = out_path / f"{png_file.stem}.txt"
        logger.info(f"Processing: {png_file.name}")

        try:
            cleaned = preprocess_image(
                input_path=png_file,
                scale_factor=scale_factor,
                use_adaptive=use_adaptive,
            )

            if save_cleaned_images:
                cleaned_dir = out_path / "cleaned_images"
                cleaned_dir.mkdir(exist_ok=True)
                cv2.imwrite(str(cleaned_dir / png_file.name), cleaned)

            # Use oem=1 if passing custom tessdata_best directory, otherwise oem=3
            oem_mode = 1 if tessdata_dir else 3

            text, tess_log = run_tesseract_with_logging(
                image_array=cleaned,
                lang="eng",
                psm=6,
                oem=oem_mode,
                tessdata_dir=tessdata_dir,
            )

            if tess_log:
                logger.info(f"Tesseract log for {png_file.name}:\n{tess_log}")

            txt_file.write_text(text, encoding="utf-8")
            logger.info(f"Saved: {txt_file.name} ({len(text)} chars)")

        except Exception as e:
            logger.error(f"Failed processing {png_file.name}: {e}")

    logger.info("Batch OCR complete.")


if __name__ == "__main__":
    batch_process_directory(
        input_dir=".",              # Directory containing vol1-001.png, etc.
        output_dir="./extracted_text",    # Where .txt files and ocr_batch.log will be saved
        log_file="ocr_batch.log",
        save_cleaned_images=False,        # Set True if you want to inspect preprocessed PNGs
        scale_factor=2.0,
        use_adaptive=True,
        # tessdata_dir="/home/brad/src/Tesseract/models",  # Uncomment to use tessdata_best
    )
