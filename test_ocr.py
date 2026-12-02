from rapidocr_onnxruntime import RapidOCR

engine = RapidOCR()
result, _ = engine(r"C:\plates\2.jpg")

if result:
    for _, text, score in result:
        print(f"Текст: {text} | уверенность: {score:.2f}")
else:
    print("Текст не найден")