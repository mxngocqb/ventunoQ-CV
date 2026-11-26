# On the board: sudo apt install -y build-essential qairt-libs qairt-dsp-binaries   then   make
CFLAGS = -O2 -Wall -Wno-unused-function -Iinclude/QNN
all: classify detect depth segment vit
%: %.c qnn.h image.h
	gcc $(CFLAGS) -o $@ $< -ldl -lm
clean:
	rm -f classify detect depth segment vit *.png
