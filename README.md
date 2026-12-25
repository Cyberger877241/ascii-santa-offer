# ascii santa offer

Santa flies over and drops an internship offer on your Christmas tree. Everything on screen is ASCII, drawn live in Python.

![preview](preview.gif)

## run it

```
git clone https://github.com/Cyberger877241/ascii-santa-offer.git
cd ascii-santa-offer
pip install -r requirements.txt
python santa_offer.py --fullscreen
```

On Windows, if `python` isn't found, use `py -m pip install -r requirements.txt` and `py santa_offer.py --fullscreen`.

`f` fullscreen, `space` pause, `r` restart, `q` quit

## make it yours

```
python santa_offer.py --company "Jane Street" --role "quant intern" --name kavin
```

| flag | default |
| --- | --- |
| `--company` | Google |
| `--role` | software engineer intern |
| `--term` | summer 2027 |
| `--status` | accepted |
| `--headline` | internship offer |
| `--name` | off, adds a TO line |
| `--export clip.mp4` | saves one 16 second loop as a video |

Company names up to 7 letters get the big font.

## how it works

Each frame gets painted as a small normal image with OpenCV, then shrunk to 200x90 so every pixel is one character. Brightness picks the character, the pixel picks the color, and a blur on top gives it the glow. The tree is a flat noise texture wrapped around a cone, which is why it looks like it spins.

Just for fun. Not affiliated with any company you put on the card.

made by [@quant_kavin](https://instagram.com/quant_kavin)
