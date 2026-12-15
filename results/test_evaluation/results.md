
CIFAR-10 (test set: 10000 images, used once)
| Model | Parameters | Final training loss | Final validation loss | Validation accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 | Training time (min) | Seconds per epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN-A | 1,193,226 | 0.7392 | 0.7721 | 0.7324 | 0.7284 | 0.7279 | 0.7284 | 0.7271 | 17.9 | 43 |
| CNN-B | 1,148,874 | 0.0568 | 0.2687 | 0.9166 | 0.9098 | 0.9101 | 0.9098 | 0.9099 | 9.3 | 22 |
Best model by validation accuracy: CNN-B
| Class | Precision | Recall | F1 |
|---|---|---|---|
| airplane | 0.912 | 0.918 | 0.915 |
| automobile | 0.963 | 0.960 | 0.961 |
| bird | 0.883 | 0.864 | 0.874 |
| cat | 0.811 | 0.821 | 0.816 |
| deer | 0.888 | 0.931 | 0.909 |
| dog | 0.864 | 0.859 | 0.862 |
| frog | 0.937 | 0.933 | 0.935 |
| horse | 0.953 | 0.923 | 0.938 |
| ship | 0.955 | 0.951 | 0.953 |
| truck | 0.936 | 0.938 | 0.937 |

Tiny ImageNet-200 (test set: 10000 images, used once)
| Model | Parameters | Final training loss | Final validation loss | Validation accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 | Training time (min) | Seconds per epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN-C8 | 1,224,616 | 1.3073 | 1.8987 | 0.5407 | 0.5490 | 0.5483 | 0.5490 | 0.5455 | 35.5 | 85 |
| CNN-C16 | 2,793,256 | 0.7817 | 1.7706 | 0.5700 | 0.5710 | 0.5728 | 0.5710 | 0.5694 | 68.7 | 165 |
| ResNet-R16 | 2,837,320 | 0.6320 | 1.6827 | 0.5918 | 0.5990 | 0.6035 | 0.5990 | 0.5983 | 79.7 | 191 |
Best model by validation accuracy: ResNet-R16
Lowest recall: plunger 0.16, syringe 0.22, drumstick 0.28, pop bottle 0.28, reel 0.30
Highest recall: dugong 0.94, goldfish 0.92, school bus 0.92, bullet train 0.90, triumphal arch 0.88
Most frequent confusions (true -> predicted, count of 50): tabby -> Egyptian cat (14); pop bottle -> beer bottle (13); sports car -> convertible (12); beer bottle -> pop bottle (11); lakeside -> seashore (10); frying pan -> wok (10); beach wagon -> convertible (10); magnetic compass -> stopwatch (10)
