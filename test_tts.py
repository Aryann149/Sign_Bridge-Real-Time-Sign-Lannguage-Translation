import pyttsx3

text = "Hello! This is the SignBridge three D avatar."

engine = pyttsx3.init()
engine.setProperty("rate", 165)

engine.save_to_file(text, "test_speech.wav")
engine.runAndWait()
engine.stop()

print("Created test_speech.wav")