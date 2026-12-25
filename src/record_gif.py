"""Record the ROM typing a story into an animated GIF (PyBoy, real-time pacing)."""
import sys
from PIL import Image
from pyboy import PyBoy

rom, out = sys.argv[1], sys.argv[2]
seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 40
prompt = int(sys.argv[4]) if len(sys.argv) > 4 else 0
scale = 2

pb = PyBoy(rom, window='null', cgb=True, sound_emulated=False)
pb.set_emulation_speed(0)
frames = []


def grab():
    im = pb.screen.image.convert('RGB')
    frames.append(im.resize((160 * scale, 144 * scale), Image.NEAREST))


for i in range(90):
    pb.tick(1, i % 6 == 0)
    if i % 6 == 0:
        grab()
for _ in range(prompt):
    pb.button('down'); pb.tick(8, True); grab()
pb.button('a')
step = 4                                   # 15 fps
for i in range(int(seconds * 60 / step)):
    pb.tick(step, True)
    grab()
pb.stop(save=False)
pal = frames[-1].quantize(colors=16)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save(out, save_all=True, append_images=q[1:], duration=int(1000 * step / 60), loop=0, optimize=True)
print('wrote', out, len(q), 'frames')
