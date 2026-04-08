# Objaverse Cache Setup Guide

## Problem
Objaverse annotations (~798,759 objects) take 30-60 seconds to download every time you run the app.

## Solution
Save the annotations **locally once**, then load from disk instantly on every run.

---

## Setup (One-Time, ~30-60 seconds)

### Step 1: Run Cache Generation
```bash
cd d:\GloveScan
python objaverse_fetcher.py --generate-cache
```

**Output** (you'll see progress):
```
======================================================================
OBJAVERSE CACHE GENERATION (ONE-TIME SETUP)
======================================================================
Downloading ~798K object annotations from Objaverse...
This will take 30-60 seconds. Sit tight!

[DOWNLOADING] Fetching annotations (this may take a while)...
 52%|████████████████▌                   | ...  (progress bar)
[DOWNLOADED] ✓ Got 798759 objects
[SAVING] Writing to disk...
[SAVED] ✓ Cache saved to: C:\Users\Gowtham\.glovescan_objaverse_cache.json

======================================================================
✅ SETUP COMPLETE!
======================================================================
From now on, the app will load INSTANTLY when you run it.
You never need to run this command again!
```

### Step 2: Run App Normally
```bash
python main.py
```

**Output** (instant, no waiting):
```
[OBJAVERSE] Loading annotations from local cache...
[OBJAVERSE] ✓ Loaded 798759 objects from disk cache
```

---

## Where Is The Cache Saved?
- **Windows**: `C:\Users\<YourUsername>\.glovescan_objaverse_cache.json` (~665 MB)
- **Mac**: `~/.glovescan_objaverse_cache.json`
- **Linux**: `~/.glovescan_objaverse_cache.json`

## Details
- **File Size**: ~665 MB (JSON format, compressed with gzip would be ~100 MB)
- **Load Time**: <1 second from disk
- **Internet Required**: Only for initial `--generate-cache` command
- **Persistence**: Cache stays on disk until manually deleted

---

## Troubleshooting

### "Cache not found" message when running app?
```bash
# Just run setup once:
python objaverse_fetcher.py --generate-cache
```

### Want to regenerate cache?
```bash
# Delete old cache and regenerate:
del C:\Users\Gowtham\.glovescan_objaverse_cache.json
python objaverse_fetcher.py --generate-cache
```

### Still slow even after setup?
- Make sure the cache file exists: `C:\Users\<YourUsername>\.glovescan_objaverse_cache.json`
- Check file size is ~665 MB
- Try running setup again if corrupted

---

## How It Works

### Before (Slow - Every Run)
```
app start → fetch 798K annotations from API (30-60s) → search → download mesh
```

### After (Fast - Every Run)
```
app start → load cache from disk (<1s) → search → download mesh
```

## Next Steps
1. Run: `python objaverse_fetcher.py --generate-cache`
2. Wait 30-60 seconds
3. Run: `python main.py` (now instant!)
