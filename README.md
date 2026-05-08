# 🖱️ AirTouch – AI Virtual Mouse using Hand Detection

AirTouch is a computer vision–based **virtual mouse system** that allows users to control their computer cursor using **hand gestures**, eliminating the need for a physical mouse. Using real-time hand tracking and gesture recognition, AirTouch transforms simple finger movements into cursor actions like movement, clicks, drag, and scrolling.

## 🚀 Features

✅ Real-time hand detection  
✅ Cursor movement using finger tracking  
✅ Left click gesture recognition  
✅ Right click gesture recognition  
✅ Drag and drop support  
✅ Scroll control using gestures  
✅ Smooth cursor movement  
✅ Lightweight and efficient  
✅ Touchless human-computer interaction  

---

## 🛠 Tech Stack

- **Python**
- **OpenCV**
- **MediaPipe**
- **NumPy**
- **PyAutoGUI**
- **Computer Vision**
- **Gesture Recognition**

---

## 📌 How It Works

AirTouch uses your webcam feed to:

1. Detect your hand in real-time  
2. Track finger landmarks  
3. Recognize specific gestures  
4. Map hand movement to screen coordinates  
5. Convert gestures into mouse actions  

### Gesture Mapping

| Gesture | Action |
|--------|--------|
| Index finger up | Move Cursor |
| Index + Thumb pinch | Left Click |
| Two finger gesture | Right Click |
| Pinch + hold | Drag |
| Swipe up/down | Scroll |

---

## 📂 Project Structure

```bash
AirTouch/
│── main.py
│── hand_tracking.py
│── mouse_controller.py
│── requirements.txt
│── README.md
│── assets/
│   ├── demo.gif
│   └── screenshots/
```

---

## ⚙ Installation

Clone the repository:

```bash
git clone https://github.com/varunlikhitkar/AirTouch.git
cd AirTouch
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

---

## 📦 Requirements

```txt
opencv-python
mediapipe
numpy
pyautogui
```

Install manually:

```bash
pip install opencv-python mediapipe numpy pyautogui
```

---

## 💡 Applications

- Touchless computing  
- Accessibility assistance  
- Smart classrooms  
- Interactive kiosks  
- Gaming controls  
- Presentation control  
- Future HCI research  

---

## 📸 Demo

Add screenshots / GIF here:

```md
![Demo](assets/demo.gif)
```

---

## 🔮 Future Improvements

- Multi-hand support  
- Custom gesture mapping  
- Voice + gesture hybrid control  
- AI gesture learning  
- Better low-light detection  
- Cross-platform optimization  
- Mobile integration  

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the project  
2. Create your feature branch  

```bash
git checkout -b feature/AmazingFeature
```

3. Commit your changes  

```bash
git commit -m "Added AmazingFeature"
```

4. Push to branch  

```bash
git push origin feature/AmazingFeature
```

5. Open a Pull Request

---

## 👨‍💻 Author

**Varun Likhitkar**  
AI / Computer Vision Developer

GitHub: https://github.com/varunlikhitkar

---

## ⭐ Support

If you like this project:

⭐ Star the repo  
🍴 Fork it  
🛠 Contribute to it  

---

## License

This project is licensed under the MIT License.
