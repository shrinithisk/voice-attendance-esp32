# Results – Voice Attendance (TinyML)

Classes: Hasini, Roopa, Shanthiv, Shrinithi, Sundar Ram, Tarun, noise  
Test clips: 57 (not used for training)  
Weights pruned: 50%  

| Model | Size (KB) | Zipped size (KB) | Size vs FP32 | Test accuracy | Laptop inference (ms) |
|---|---|---|---|---|---|
| FP32 baseline | 268.9 | 246.1 | 100% | 98.2% | 0.09 |
| Pruned 50% (FP32) | 268.9 | 145.8 | 100% | 98.2% | 0.08 |
| PTQ INT8 | 74.0 | 47.9 | 28% | 98.2% | 0.06 |
| QAT INT8 | 72.9 | 54.2 | 27% | 98.2% | 0.06 |

**Deployed on ESP32:** QAT INT8 (72.9 KB, 98.2% test accuracy)

ESP32 inference time and RAM (tensor arena) are printed on the Serial Monitor at boot and shown on the OLED test screen.

![Training curves](training_curves.png)

![Confusion matrix](confusion_matrix.png)
