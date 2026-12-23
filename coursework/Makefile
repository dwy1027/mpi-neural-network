CC = mpicc
CFLAGS = -O2 -Wall
LDLIBS = -lm

SRCS = main.c \
	common/common.c \
	layer/layer.c \
	training/training.c \
	configuration/config.c \
	initialize/initialize.c \
	randomizer/randomizer.c

TARGET = main

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDLIBS)

clean:
	rm -f $(TARGET) *.o common/*.o layer/*.o training/*.o configuration/*.o initialize/*.o randomizer/*.o
