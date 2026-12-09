for img in *.png; do
  echo "$img"
  tesseract "$img" "${img%.png}" -l eng
done
