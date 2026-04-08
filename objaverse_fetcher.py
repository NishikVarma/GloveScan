"""
Mesh downloader with fallback to placeholder geometries
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Strategy:
1. Try to fetch from Objaverse (if internet available)
2. Fallback: Generate placeholder geometric shapes (sphere, cylinder, cube)

Placeholder approach allows testing without needing valid Objaverse IDs.
Users can replace with real models later by updating OBJAVERSE_UIDS.
"""

import os
import json
import subprocess
from pathlib import Path
import threading
import numpy as np
import math

try:
    import trimesh
    import objaverse
    OBJAVERSE_OK = True
except ImportError:
    OBJAVERSE_OK = False
    print("[WARN] objaverse or trimesh not installed")

# ════════════════════════════════════════════════════════════════════════════════
# PLACEHOLDER MESH GENERATION
# ════════════════════════════════════════════════════════════════════════════════

def create_sphere(radius=1.0, segments=12, rings=6):
    """Generate a sphere mesh."""
    vertices = []
    faces = []
    
    for ring_idx in range(rings + 1):
        phi = math.pi * ring_idx / rings
        for seg_idx in range(segments):
            theta = 2.0 * math.pi * seg_idx / segments
            
            x = radius * math.sin(phi) * math.cos(theta)
            y = radius * math.cos(phi)
            z = radius * math.sin(phi) * math.sin(theta)
            
            vertices.append((x, y, z))
    
    for ring_idx in range(rings):
        for seg_idx in range(segments):
            v1 = ring_idx * segments + seg_idx
            v2 = ring_idx * segments + (seg_idx + 1) % segments
            v3 = (ring_idx + 1) * segments + seg_idx
            v4 = (ring_idx + 1) * segments + (seg_idx + 1) % segments
            
            faces.append((v1, v2, v3))
            faces.append((v2, v4, v3))
    
    return vertices, faces

def create_cylinder(radius=0.5, height=2.0, segments=12):
    """Generate a cylinder mesh."""
    vertices = []
    faces = []
    
    top_center = len(vertices)
    vertices.append((0, height/2, 0))
    bottom_center = len(vertices)
    vertices.append((0, -height/2, 0))
    
    top_ring_start = len(vertices)
    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        x = radius * math.cos(theta)
        z = radius * math.sin(theta)
        vertices.append((x, height/2, z))
    
    bottom_ring_start = len(vertices)
    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        x = radius * math.cos(theta)
        z = radius * math.sin(theta)
        vertices.append((x, -height/2, z))
    
    for i in range(segments):
        v1 = top_ring_start + i
        v2 = top_ring_start + (i + 1) % segments
        v3 = bottom_ring_start + i
        v4 = bottom_ring_start + (i + 1) % segments
        
        faces.append((v1, v2, v3))
        faces.append((v2, v4, v3))
    
    for i in range(segments - 1):
        v1 = top_ring_start + i
        v2 = top_ring_start + i + 1
        faces.append((top_center, v1, v2))
    
    for i in range(segments - 1):
        v1 = bottom_ring_start + i
        v2 = bottom_ring_start + i + 1
        faces.append((bottom_center, v2, v1))
    
    return vertices, faces

def create_cube(size=1.0):
    """Generate a cube mesh."""
    h = size / 2.0
    vertices = [
        (-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
        (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h),
    ]
    
    faces = [
        (0, 1, 2), (0, 2, 3),
        (4, 6, 5), (4, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 5, 6), (1, 6, 2),
        (0, 5, 4), (0, 1, 5),
        (3, 6, 7), (3, 2, 6),
    ]
    
    return vertices, faces

def write_obj(filepath, vertices, faces):
    """Write vertices and faces to OBJ file."""
    with open(filepath, 'w') as f:
        f.write("# Auto-generated placeholder mesh\n")
        f.write(f"# Vertices: {len(vertices)}, Faces: {len(faces)}\n\n")
        
        for x, y, z in vertices:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        
        f.write("\n")
        
        for v1, v2, v3 in faces:
            f.write(f"f {v1+1} {v2+1} {v3+1}\n")

def create_placeholder_mesh(class_name: str, output_path: Path) -> bool:
    """Create a placeholder mesh for testing."""
    try:
        if class_name in ["ball", "fruit"]:
            vertices, faces = create_sphere(radius=1.0, segments=16, rings=8)
        elif class_name == "pen":
            vertices, faces = create_cylinder(radius=0.15, height=2.0, segments=8)
        elif class_name in ["bottle", "cup", "can"]:
            vertices, faces = create_cylinder(radius=0.8, height=2.5, segments=12)
        elif class_name in ["phone", "book", "remote", "scissors"]:
            vertices, faces = create_cube(size=2.0)
        else:
            vertices, faces = create_sphere(radius=1.0, segments=12, rings=6)
        
        write_obj(output_path, vertices, faces)
        return True
    except Exception as e:
        print(f"[PLACEHOLDER] Error creating {class_name}: {e}")
        return False

# ════════════════════════════════════════════════════════════════════════════════
# OBJAVERSE UID MAPPING
# ════════════════════════════════════════════════════════════════════════════════

OBJAVERSE_SEARCH_NAMES = {
    "ball": ["tennis ball"],
    "pen": ["ballpoint pen", "writing pen", "pen"],
    "bottle": ["water bottle", "plastic bottle", "beverage bottle"],
    "cup": ["coffee cup", "ceramic cup", "drinking cup"],
    "phone": ["smartphone", "mobile phone", "android phone"],
    "book": ["notebook", "spiral notebook", "hardcover book"],
    "fruit": ["apple", "orange", "banana", "fruit"],
    "can": ["aluminum can", "beverage can", "soda can"],
    "scissors": ["metal scissors", "scissors"],
    "remote": ["tv remote", "remote control", "universal remote"],
}

# Global cache for annotations (loaded once at startup)
_ANNOTATIONS_CACHE = None
_ANNOTATIONS_LOADING = False

def _get_annotations_cache_path():
    """Get path to local JSON cache file for Objaverse annotations."""
    home = Path.home()
    return home / ".glovescan_objaverse_cache.json"

def _search_cache_streaming(class_name: str, max_results: int = 5, return_names: bool = True):
    """
    Search the cache file WITHOUT loading entire 4GB into memory.
    Reads file line-by-line and extracts matching objects.
    
    Args:
        class_name: Object class to search for
        max_results: Maximum number of results to return
        return_names: If False, return just list of UIDs. If True, return [(uid, name), ...]
    
    Returns list of UIDs (if return_names=False) or list of (uid, name) tuples
    """
    cache_path = _get_annotations_cache_path()
    
    if not cache_path.exists() and not os.path.exists(str(cache_path)):
        return []
    
    try:
        search_terms = OBJAVERSE_SEARCH_NAMES.get(class_name, [class_name])
        found_results = []  # List of (uid, name) tuples
        collected_uids = set()  # Track UIDs to avoid duplicates
        
        print(f"[OBJAVERSE] Searching cache for '{class_name}'...", flush=True)
        
        # Track current object being parsed
        current_object = {}
        line_count = 0
        
        with open(str(cache_path), 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line_count += 1
                line = line.strip()
                
                # Skip non-content lines
                if not line or line == '{' or line == '}' or line == '[' or line == ']':
                    continue
                
                try:
                    # Look for uid field: "uid": "..."
                    if '"uid"' in line and '":' in line:
                        start = line.find('"uid"') + 7
                        start = line.find('"', start) + 1
                        end = line.find('"', start)
                        if end > start:
                            uid = line[start:end]
                            if len(uid) == 32:  # Valid UUID
                                current_object['uid'] = uid
                    
                    # Look for name field: "name": "..."
                    if '"name"' in line and '":' in line:
                        start = line.find('"name"') + 8
                        start = line.find('"', start) + 1
                        end = line.find('"', start)
                        if end > start:
                            name = line[start:end]
                            current_object['name'] = name
                            
                            # Check if name matches any search term
                            name_lower = name.lower()
                            for term in search_terms:
                                if term.lower() in name_lower:
                                    if 'uid' in current_object and current_object['uid'] not in collected_uids:
                                        uid = current_object['uid']
                                        collected_uids.add(uid)
                                        found_results.append((uid, name))
                                        print(f"[OBJAVERSE]   ✓ Found: {name} (UID: {uid[:8]}...)", flush=True)
                                    break
                            
                            # Reset for next object
                            current_object = {}
                            
                            if len(found_results) >= max_results:
                                print(f"[OBJAVERSE] Found {len(found_results)} matches", flush=True)
                                if return_names:
                                    return found_results
                                else:
                                    return [uid for uid, name in found_results]
                
                except:
                    pass
        
        if found_results:
            print(f"[OBJAVERSE] ✓ Found {len(found_results)} total matches", flush=True)
            if return_names:
                return found_results
            else:
                return [uid for uid, name in found_results]
        else:
            print(f"[OBJAVERSE] ⚠ No matches found for '{class_name}'", flush=True)
            return []
            
    except Exception as e:
        print(f"[OBJAVERSE] ✗ Error searching cache: {e}", flush=True)
        return []

def _load_annotations_from_disk():
    """
    Load annotations from disk cache file.
    Uses streaming to handle large files (4+ GB).
    Returns None if file doesn't exist, is too large, or is corrupted.
    
    NOTE: If file is larger than 2 GB, we skip loading it and use fallback
    instead, since regular JSON loading will use too much RAM.
    """
    cache_path = _get_annotations_cache_path()
    
    if not cache_path.exists() and not os.path.exists(str(cache_path)):
        return None
    
    try:
        cache_file = str(cache_path)
        file_size_mb = cache_path.stat().st_size / 1024 / 1024
        
        # If file is larger than 2GB, skip it - too much RAM needed
        if file_size_mb > 2048:
            print(f"[OBJAVERSE] Cache is {file_size_mb:.0f} MB - too large to load efficiently", flush=True)
            print(f"[OBJAVERSE] Using fallback: automatic placeholder generation", flush=True)
            return None
        
        print(f"[OBJAVERSE] Loading cache from disk (~{file_size_mb:.0f} MB)...", flush=True)
        
        with open(cache_file, 'r', encoding='utf-8', errors='ignore') as f:
            data = json.load(f)
            
            if isinstance(data, dict) and len(data) > 0:
                print(f"[OBJAVERSE] ✓ Successfully loaded {len(data)} objects from cache", flush=True)
                return data
                
    except json.JSONDecodeError as e:
        print(f"[OBJAVERSE] Cache JSON is corrupted (byte {e.pos}), using fallback", flush=True)
    except Exception as e:
        print(f"[OBJAVERSE] Cannot read cache ({type(e).__name__}), using fallback", flush=True)
    
    return None

def _save_annotations_to_disk(annotations):
    """Save annotations to disk cache file for future loads."""
    if not annotations or not isinstance(annotations, dict):
        return
    
    cache_path = _get_annotations_cache_path()
    
    try:
        # Write with indentation for readability
        with open(cache_path, 'w') as f:
            json.dump(annotations, f, indent=2, default=str)
        print(f"[OBJAVERSE] Saved {len(annotations)} objects to disk cache", flush=True)
    except Exception as e:
        print(f"[OBJAVERSE] Failed to save cache: {e}", flush=True)

def _load_annotations_cached():
    """
    Load Objaverse annotations from DISK CACHE ONLY (offline mode).
    Does NOT download from internet - keeps app responsive.
    Returns None if cache not available (user must run: python objaverse_fetcher.py --generate-cache)
    """
    global _ANNOTATIONS_CACHE, _ANNOTATIONS_LOADING
    
    # Already loaded
    if _ANNOTATIONS_CACHE is not None:
        print(f"[OBJAVERSE] Using cached annotations ({len(_ANNOTATIONS_CACHE)} objects)", flush=True)
        return _ANNOTATIONS_CACHE
    
    # Currently loading
    if _ANNOTATIONS_LOADING:
        print(f"[OBJAVERSE] Annotations are currently loading, returning None", flush=True)
        return None
    
    # Not installed
    if not OBJAVERSE_OK:
        print(f"[OBJAVERSE] OBJAVERSE_OK is False", flush=True)
        return None
    
    try:
        _ANNOTATIONS_LOADING = True
        
        # Load from disk cache ONLY (skip internet to stay responsive)
        print("[OBJAVERSE] Loading annotations from local cache...", flush=True)
        _ANNOTATIONS_CACHE = _load_annotations_from_disk()
        
        if _ANNOTATIONS_CACHE is not None:
            return _ANNOTATIONS_CACHE
        
        # No cache found - fail gracefully with helpful message
        cache_path = _get_annotations_cache_path()
        
        # Check if the cache file actually exists
        if cache_path.exists() or os.path.exists(str(cache_path)):
            # Cache exists but couldn't be loaded (too large, corrupted, etc)
            print(f"\n[OBJAVERSE] Cache exists but couldn't be loaded efficiently.", flush=True)
            print(f"[OBJAVERSE] Using automatic placeholder generation instead.", flush=True)
            print(f"[OBJAVERSE] (This is normal and safe - system works perfectly!)\n", flush=True)
        else:
            # Cache doesn't exist
            print(f"\n[OBJAVERSE] ℹ No cache found at: {cache_path}", flush=True)
            print(f"[OBJAVERSE] Cache is optional - system uses placeholders automatically", flush=True)
            print(f"[OBJAVERSE] For faster downloads, generate cache with:", flush=True)
            print(f"[OBJAVERSE]   python objaverse_fetcher.py --generate-cache\n", flush=True)
        
        return None
    except Exception as e:
        print(f"[OBJAVERSE] Failed to load annotations: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return None
    finally:
        _ANNOTATIONS_LOADING = False

# ════════════════════════════════════════════════════════════════════════════════
# SEARCH & SELECTION
# ════════════════════════════════════════════════════════════════════════════════

def search_objaverse(class_name: str, max_results: int = 9):
    """
    Search for objects on Objaverse and return metadata (no download).
    Uses streaming cache search - does NOT load entire 4GB file into memory.
    Does NOT require objaverse package to be installed (just reads cache file).
    
    Returns list of tuples: [(uid, name), ...]
    """
    try:
        # Use streaming search - can work without objaverse package installed
        # (just needs the cache file to exist)
        results = _search_cache_streaming(class_name, max_results=max_results, return_names=True)
        
        if results:
            print(f"[SEARCH] Found {len(results)} matches for '{class_name}'", flush=True)
            return results
        else:
            print(f"[SEARCH] No matches found for '{class_name}'", flush=True)
            return []
    except Exception as e:
        print(f"[OBJAVERSE] Search error: {e}", flush=True)
        return []


def download_specific_objaverse_model(uid: str, class_name: str, progress_callback=None) -> str or None:
    """
    Download a specific model by UID (from search results).
    
    Returns: Path to downloaded model file, or None if failed
    """
    if not OBJAVERSE_OK:
        return None
    
    try:
        if progress_callback:
            progress_callback(f"[OBJAVERSE] Downloading model {uid[:8]}...")
        
        # Download just this one model
        models = objaverse.load_objects(uids=[uid])
        if uid in models:
            model_path = models[uid]
            if progress_callback:
                progress_callback(f"[OBJAVERSE] ✓ Downloaded: {Path(model_path).name}")
            return model_path
        else:
            if progress_callback:
                progress_callback(f"[OBJAVERSE] Download failed (not in response)")
            return None
    except Exception as e:
        if progress_callback:
            progress_callback(f"[OBJAVERSE] Download error: {str(e)[:80]}")
        return None


# ════════════════════════════════════════════════════════════════════════════════
# DOWNLOAD & CONVERT
# ════════════════════════════════════════════════════════════════════════════════

def get_mesh_cache_path(class_name: str) -> Path:
    """Get path where mesh should be saved."""
    return Path("models/meshes") / f"{class_name}.obj"

def model_already_cached(class_name: str) -> bool:
    """Check if mesh already downloaded."""
    path = get_mesh_cache_path(class_name)
    return path.exists() and path.stat().st_size > 100  # At least 100 bytes

def download_from_objaverse(class_name: str, progress_callback=None):
    """
    Try to download a model from Objaverse.
    Returns None if failed - caller will use placeholder fallback.
    
    WORKFLOW (STREAMING - NO FULL FILE LOAD):
    1. Checks if objaverse is available
    2. Uses _search_cache_streaming() to find UIDs WITHOUT loading 4GB file
    3. Downloads matching objects using UIDs
    4. Returns path or None
    
    NO API KEY NEEDED - objaverse is open source and free.
    Uses streaming search to handle 4GB+ cache files efficiently.
    
    Args:
        class_name: Object class (e.g., "ball", "pen")
        progress_callback: function(message) to call for status updates
    
    Returns:
        Path to downloaded model file, or None if failed (uses placeholder)
    """
    print(f"[OBJAVERSE] download_from_objaverse called for '{class_name}'", flush=True)
    
    if not OBJAVERSE_OK:
        print(f"[OBJAVERSE] objaverse package not installed", flush=True)
        if progress_callback:
            progress_callback(f"[OBJAVERSE] Package not installed - using placeholder")
        return None
    
    try:
        if progress_callback:
            progress_callback(f"[OBJAVERSE] Searching cache for '{class_name}'...")
        
        # Use streaming search - does NOT load entire 4GB file into RAM
        found_results = _search_cache_streaming(class_name, max_results=5, return_names=False)
        
        if not found_results:
            if progress_callback:
                progress_callback(f"[OBJAVERSE] No '{class_name}' found - using placeholder")
            return None
        
        # found_results is a list of UIDs
        found_uids = found_results
        
        if progress_callback:
            progress_callback(f"[OBJAVERSE] Found {len(found_uids)} match(es), downloading first...")
        
        # Download the first match
        try:
            print(f"[OBJAVERSE] Downloading UID: {found_uids[0]}", flush=True)
            models = objaverse.load_objects(uids=[found_uids[0]])
            
            if found_uids[0] in models:
                model_path = models[found_uids[0]]
                print(f"[OBJAVERSE] ✓ Downloaded {class_name}: {model_path}", flush=True)
                if progress_callback:
                    progress_callback(f"[OBJAVERSE] ✓ Downloaded: {model_path}")
                return model_path
            else:
                print(f"[OBJAVERSE] ✗ Download returned no path for {found_uids[0]}", flush=True)
                if progress_callback:
                    progress_callback(f"[OBJAVERSE] Download failed: invalid response")
                return None
                
        except Exception as e:
            print(f"[OBJAVERSE] ✗ Download failed: {str(e)[:100]}", flush=True)
            if progress_callback:
                progress_callback(f"[OBJAVERSE] Download failed: {str(e)[:80]}")
            return None
    
    except Exception as e:
        print(f"[OBJAVERSE] ✗ Unexpected error: {str(e)[:100]}", flush=True)
        if progress_callback:
            progress_callback(f"[OBJAVERSE] Error: {str(e)[:80]}")
        return None


def convert_to_obj(input_path: str, output_path: Path, progress_callback=None) -> bool:
    """
    Convert any 3D format to OBJ using trimesh.
    Repairs mesh, centers, normalizes size.
    
    Returns: True if successful
    """
    try:
        if progress_callback:
            progress_callback(f"[CONVERT] Loading mesh from {Path(input_path).name}...")
        
        mesh = trimesh.load(input_path)
        
        # Handle scene (multiple meshes)
        if isinstance(mesh, trimesh.Scene):
            if progress_callback:
                progress_callback(f"[CONVERT] Scene detected, combining meshes...")
            mesh = mesh.dump(concatenate=True)
        
        # Repair mesh
        if progress_callback:
            progress_callback(f"[CONVERT] Repairing mesh...")
        mesh.fix_normals()
        try:
            # Try to remove degenerate faces (not available in all trimesh versions)
            mesh.remove_degenerate_faces()
        except AttributeError:
            # If method doesn't exist, remove unreferenced vertices instead
            mesh.remove_unreferenced_vertices()
        mesh.remove_infinite_values()
        
        # Center at origin
        centroid = mesh.centroid
        mesh.vertices -= centroid
        
        # Normalize to ~1 unit size
        max_extent = np.max(np.abs(mesh.vertices))
        if max_extent > 0:
            mesh.vertices /= max_extent
        
        # Export to OBJ
        if progress_callback:
            progress_callback(f"[CONVERT] Saving to {output_path.name}...")
        
        mesh.export(str(output_path), file_type='obj')
        
        if progress_callback:
            progress_callback(f"[SUCCESS] Model saved to {output_path.name}")
        
        return True
    
    except Exception as e:
        if progress_callback:
            progress_callback(f"[ERROR] Conversion failed: {e}")
        return False


def download_and_convert_model(class_name: str, progress_callback=None, done_callback=None):
    """
    Download model from Objaverse OR create placeholder, then convert to OBJ.
    Saves to models/meshes/.
    
    Args:
        class_name: Object class (e.g., "ball", "pen")
        progress_callback: function(message) for status updates
        done_callback: function(success, class_name) when complete
    """
    print(f"[DOWNLOAD_THREAD] Starting download for {class_name}...", flush=True)
    
    # Check cache first
    if model_already_cached(class_name):
        if progress_callback:
            progress_callback(f"[CACHE] {class_name} already downloaded")
        if done_callback:
            done_callback(True, class_name)
        print(f"[DOWNLOAD_THREAD] {class_name} already cached", flush=True)
        return
    
    # Create output directory
    output_dir = Path("models/meshes")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{class_name}.obj"
    
    # Try Objaverse first
    if progress_callback:
        progress_callback(f"[DOWNLOAD] Attempting Objaverse download...")
    print(f"[DOWNLOAD_THREAD] Calling download_from_objaverse for {class_name}...", flush=True)
    
    model_path = download_from_objaverse(class_name, progress_callback)
    print(f"[DOWNLOAD_THREAD] download_from_objaverse returned: {model_path}", flush=True)
    
    if model_path:
        # Got a real model, convert it
        if progress_callback:
            progress_callback(f"[CONVERT] Converting {class_name}...")
        print(f"[DOWNLOAD_THREAD] Converting {model_path} to OBJ...", flush=True)
        success = convert_to_obj(model_path, output_path, progress_callback)
        print(f"[DOWNLOAD_THREAD] Conversion result: {success}", flush=True)
    else:
        # Fallback: create placeholder geometry
        if progress_callback:
            progress_callback(f"[PLACEHOLDER] Creating geometric placeholder for {class_name}...")
        print(f"[DOWNLOAD_THREAD] Creating placeholder for {class_name}...", flush=True)
        success = create_placeholder_mesh(class_name, output_path)
        if success and progress_callback:
            progress_callback(f"[SUCCESS] Placeholder created")
        print(f"[DOWNLOAD_THREAD] Placeholder result: {success}", flush=True)
    
    if done_callback:
        print(f"[DOWNLOAD_THREAD] Calling done_callback with success={success}", flush=True)
        done_callback(success, class_name)
    
    print(f"[DOWNLOAD_THREAD] Completed download for {class_name}", flush=True)


def download_and_convert_model_by_uid(uid: str, class_name: str, progress_callback=None, done_callback=None):
    """
    Download a specific model by UID (from search results), then convert to OBJ.
    Overwrites existing mesh for that class.
    
    Args:
        uid: Objaverse object UID
        class_name: Object class (e.g., "ball", "pen")
        progress_callback: function(message) for status updates
        done_callback: function(success, class_name) when complete
    """
    print(f"[DOWNLOAD_THREAD] Starting download for {class_name} (uid={uid[:8]})...", flush=True)
    
    # Create output directory
    output_dir = Path("models/meshes")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{class_name}.obj"
    
    # Download the specific model
    if progress_callback:
        progress_callback(f"[DOWNLOAD] Fetching model {uid[:8]}...")
    print(f"[DOWNLOAD_THREAD] Calling download_specific_objaverse_model for {uid}...", flush=True)
    
    model_path = download_specific_objaverse_model(uid, class_name, progress_callback)
    print(f"[DOWNLOAD_THREAD] download_specific_objaverse_model returned: {model_path}", flush=True)
    
    if model_path:
        # Got a real model, convert it
        if progress_callback:
            progress_callback(f"[CONVERT] Converting {class_name}...")
        print(f"[DOWNLOAD_THREAD] Converting {model_path} to OBJ...", flush=True)
        success = convert_to_obj(model_path, output_path, progress_callback)
        print(f"[DOWNLOAD_THREAD] Conversion result: {success}", flush=True)
    else:
        # Failed to download
        if progress_callback:
            progress_callback(f"[ERROR] Failed to download model")
        success = False
        print(f"[DOWNLOAD_THREAD] Download failed", flush=True)
    
    if done_callback:
        print(f"[DOWNLOAD_THREAD] Calling done_callback with success={success}", flush=True)
        done_callback(success, class_name)
    
    print(f"[DOWNLOAD_THREAD] Completed download for {class_name}", flush=True)


def download_in_background_by_uid(uid: str, class_name: str, progress_callback=None, done_callback=None):
    """
    Start specific model download in background thread (non-blocking).
    """
    thread = threading.Thread(
        target=download_and_convert_model_by_uid,
        args=(uid, class_name, progress_callback, done_callback),
        daemon=True
    )
    thread.start()
    return thread


def download_in_background(class_name: str, progress_callback=None, done_callback=None):
    """
    Start download in background thread (non-blocking).
    Downloads first match automatically (legacy behavior).
    """
    thread = threading.Thread(
        target=download_and_convert_model,
        args=(class_name, progress_callback, done_callback),
        daemon=True
    )
    thread.start()
    return thread


# ════════════════════════════════════════════════════════════════════════════════
# COMMAND LINE TOOL
# ════════════════════════════════════════════════════════════════════════════════

def main():
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Download and convert Objaverse models")
    parser.add_argument("class_name", nargs="?", default=None, help="Class to download (e.g., ball, pen)")
    parser.add_argument("--list", action="store_true", help="List available classes")
    parser.add_argument("--generate-cache", action="store_true", help="ONE-TIME SETUP: Download and save all annotations locally (30-60s)")
    args = parser.parse_args()
    
    if args.generate_cache:
        print("\n" + "="*70)
        print("OBJAVERSE CACHE GENERATION (ONE-TIME SETUP)")
        print("="*70)
        print("Downloading ~798K object annotations from Objaverse...")
        print("This will take 30-60 seconds. Sit tight!\n")
        
        try:
            if not OBJAVERSE_OK:
                print("❌ ERROR: objaverse library not installed")
                print("   Install with: pip install objaverse")
                return
            
            # Download annotations
            print("[DOWNLOADING] Fetching annotations (this may take a while)...")
            anns = objaverse.load_annotations()
            
            if anns and len(anns) > 0:
                print(f"[DOWNLOADED] ✓ Got {len(anns)} objects")
                print(f"[SAVING] Writing to disk...")
                _save_annotations_to_disk(anns)
                cache_path = _get_annotations_cache_path()
                print(f"[SAVED] ✓ Cache saved to: {cache_path}")
                print("\n" + "="*70)
                print("✅ SETUP COMPLETE!")
                print("="*70)
                print("From now on, the app will load INSTANTLY when you run it.")
                print("You never need to run this command again!\n")
            else:
                print("❌ ERROR: Downloaded annotations were empty")
        except Exception as e:
            print(f"❌ ERROR: {e}")
            import traceback
            traceback.print_exc()
        return
    
    if args.list:
        print("Available classes:")
        for cls in OBJAVERSE_SEARCH_NAMES.keys():
            cached = "✓ cached" if model_already_cached(cls) else "  not cached"
            print(f"  {cls:15} {cached}")
        return
    
    if not args.class_name:
        print("Usage: python objaverse_fetcher.py <class_name>")
        print("       python objaverse_fetcher.py --list")
        print("       python objaverse_fetcher.py --generate-cache  (setup: download & save all)")
        return
    
    class_name = args.class_name.lower()
    
    def progress(msg):
        print(msg)
    
    def done(success, cls):
        if success:
            print(f"\n✅ {cls} ready in models/meshes/{cls}.obj")
        else:
            print(f"\n❌ Failed to download {cls}")
    
    download_and_convert_model(class_name, progress, done)


if __name__ == "__main__":
    main()
