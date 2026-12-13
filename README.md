# Finding every instance of a new product (Task 2)

Find and label every apple and orange in one photo with **no training data and no pretrained detector**. Classical computer vision only, CPU only.

![fruits.jpg](fruits.jpg)
### got converted to
![Result: 3 apples and 5 oranges found and labelled](result.jpg)

**Result:** `{'apple': 3, 'orange': 5}`: all 8 fruits found, including both touching pairs (apple next to orange, orange next to orange).

## Files

| File | What it is |
|---|---|
| `find_objects.py` | The whole method (one script) |
| `result_named.jpg` | Output image shown above |
| `fruits.jpg` | The input photo (rename to match yours) |

## How it works

1. **Find.** The background colour is estimated from the border of the photo. Pixels whose colour differs from it (colour counts more than brightness, so soft shadows are ignored) are fruit.
2. **Separate touching fruit.** A distance transform gives one centre per fruit. Each pixel goes to the nearest centre, scaled by that fruit's size.
3. **Describe.** Each fruit gets its average colour in Lab colour space, measured on its inner region so edges don't count.
4. **Match.** Either point at one example of each class (`--seed`), or let k-means group the colours (`--k`).

The image is shrunk to 640 px wide, so it runs in milliseconds, light enough for an edge device.

## Run

```
python3 -m venv venv
source venv/bin/activate
pip install opencv-python numpy
```

Named labels, pointing at one example of each class (x,y are pixel positions in the original photo):
```
python find_objects.py fruits.jpg --seed apple:660,420 --seed orange:1660,390 --out result.jpg
```

No examples, let the colours group themselves:
```
python find_objects.py fruits.jpg --k 2
```

It prints the counts and saves the labelled image.

## Limitations

- Needs a fairly plain background and fruit away from the photo edges (the border is assumed to be background).
- Classes must differ in colour. Two classes of the same colour (green apples and green pears) would need shape features.
- Heavily overlapping or stacked fruit is not separated.
- A class with mixed colours (red and green apples) needs one `--seed` per colour variant.
