Video : https://www.youtube.com/watch?v=7JsnCk38ano

######## Antrenament + Testare model ############
1. Este necesar python + urmatoarele pachete : 
pip install numpy
pip install tensorflow
pip install tflite-runtime
2. Pentru rulare antrenament(train_sortare.py) este necesar folder cu dataset cu poze cu structura:
\dataset\hartie
        \plastic
        \metal
        \unknown
3. Pentru testare(test_tflite_folder.py) este necesar un folder cu setul cu poze cu structura:
\testnou\hartie
        \plastic
        \metal
        \unknown

Ambele foldere din repository contin doar cateva poze orientativ, pentru rulare
Atat antrenamentul cat si testarea ar dura foarte mult cu setul complet in lipsa unei placi video puternice

######## ESP8266 ###########
1. Necesar Arduino IDE
2. Pachetul pentru esp , node-mcu 1.0 esp-12e, placa esp8266 selectata


######## Raspberry PI ##########

Necesare pentru scriptul pentru raspberry pi:
pip install opencv-python
pip install numpy
pip install pillow
pip install pyserial
pip install tflite-runtime

Calea pentru model din script este: MODEL_PATH = "/home/pi/Desktop/licenta/modele/waste_sorter_bun_v2.tflite"
Va fi necesare ori modificarea caii, ori crearea la fel.

