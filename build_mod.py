"""Apply local observation hooks to an isolated offline copy. Never distribute runtime/."""
from pathlib import Path
from lab import __version__
import struct, hashlib, shutil, json, os, re, string, subprocess, sys
ROOT=Path(__file__).resolve().parent
# Where the unmodified game lives. Discovered in this order, and nothing here is game data that
# travels with the project: a shared checkout has no references/ and simply finds the owner's own
# Steam installation.
#   1. BUCKSHOT_GAME_EXE environment variable
#   2. game_path.txt (one line, full path) -- only needed when the game sits somewhere odd
#   3. references/original_game/ (this checkout's archived copy)
#   4. the Steam default path below
#   5. automatic scan of every Steam library on the machine
DEFAULT_GAME_EXE=Path(r'D:\SteamLibrary\steamapps\common\Buckshot Roulette\Buckshot Roulette_windows\Buckshot Roulette.exe')

def _steam_roots():
    """Candidate Steam installation folders (where steamapps/libraryfolders.vdf can be read)."""
    roots=[]
    def add(path):
        if not path:return
        candidate=Path(str(path).replace('/','\\'))
        if candidate not in roots:roots.append(candidate)
    if os.name=='nt':
        try:
            import winreg
        except ImportError:
            winreg=None
        if winreg is not None:
            for hive,key,value in ((winreg.HKEY_CURRENT_USER,r'Software\Valve\Steam','SteamPath'),
                                   (winreg.HKEY_LOCAL_MACHINE,r'SOFTWARE\WOW6432Node\Valve\Steam','InstallPath'),
                                   (winreg.HKEY_LOCAL_MACHINE,r'SOFTWARE\Valve\Steam','InstallPath')):
                try:
                    with winreg.OpenKey(hive,key) as handle:add(winreg.QueryValueEx(handle,value)[0])
                except OSError:pass
    for drive in string.ascii_uppercase:
        for name in ('Steam','SteamLibrary','Games\\Steam','Games\\SteamLibrary',
                     'Program Files (x86)\\Steam'):
            add('%s:\\%s'%(drive,name))
    return roots

def steam_libraries():
    """Every Steam library folder, including the ones on other drives.

    libraryfolders.vdf is the only place Steam records libraries outside its own folder, so it is
    read for each candidate root. Only the "path" lines are looked at; nothing is written.
    """
    roots=_steam_roots()
    for root in list(roots):
        vdf=root/'steamapps'/'libraryfolders.vdf'
        if not vdf.is_file():continue
        try:text=vdf.read_text(encoding='utf-8',errors='replace')
        except OSError:continue
        for match in re.finditer(r'"path"\s*"([^"]+)"',text):
            library=Path(match.group(1).replace('\\\\','\\'))
            if library not in roots:roots.append(library)
    return roots

def game_exe_in_library(library):
    """The game inside one library folder, or None. Looks at the usual layout first."""
    common=library/'steamapps'/'common'
    if not common.is_dir():return None
    for folder in sorted(common.glob('Buckshot Roulette*')):
        if not folder.is_dir():continue
        for candidate in (folder/'Buckshot Roulette_windows'/'Buckshot Roulette.exe',
                          folder/'Buckshot Roulette.exe'):
            if candidate.is_file():return candidate
        for candidate in sorted(folder.glob('*/Buckshot Roulette.exe')):
            if candidate.is_file():return candidate
    return None

def find_installed_game():
    for library in steam_libraries():
        found=game_exe_in_library(library)
        if found is not None:return found
    return None

def resolve_game_exe(root=None):
    """First existing candidate wins; the machine's own Steam installation is the last resort."""
    root=Path(root or ROOT)
    tried=[]
    candidates=[]
    if os.environ.get('BUCKSHOT_GAME_EXE'):candidates.append(Path(os.environ['BUCKSHOT_GAME_EXE']))
    config=root/'game_path.txt'
    if config.is_file():
        line=config.read_text(encoding='utf-8-sig').strip().strip('"')
        if line:candidates.append(Path(line))

    candidates.append(DEFAULT_GAME_EXE)
    for candidate in candidates:
        if candidate.is_file():return candidate
        tried.append(candidate)
    found=find_installed_game()
    if found is not None:return found
    tried.append('(automatic Steam library scan found nothing)')
    raise SystemExit('Buckshot Roulette.exe not found. Install the game from Steam, or point '
        'BUCKSHOT_GAME_EXE at it, or write its full path into game_path.txt (one line). '
        'Tried:\n  '+'\n  '.join(str(c) for c in tried))

def notify(indent,kind,args):
    return indent+'if get_tree().root.has_node("BuckshotSolverOverlay"): get_tree().root.get_node("BuckshotSolverOverlay").public_event("'+kind+'", '+args+')\n'

def patches(src):
    result={}
    round_code=(src/'RoundManager.gd').read_text(encoding='utf8')
    path=(ROOT/'mod'/'overlay.gd').as_posix()
    hook='''
func _solver_attach():
	var overlay = get_tree().root.get_node_or_null("BuckshotSolverOverlay")
	if overlay == null:
		var script = load(PATH)
		if script == null: return
		overlay = script.new()
		overlay.name = "BuckshotSolverOverlay"
		get_tree().root.add_child(overlay)
	overlay.round_manager = self
'''.replace('PATH',json.dumps(path))
    round_code=round_code.replace('func _ready():\n','func _ready():\n\tcall_deferred("_solver_attach")\n',1)+hook
    result['RoundManager.gd']=round_code
    code=(src/'InteractionManager.gd').read_text(encoding='utf8')
    anchor='func _input(event):\n'
    assert anchor in code
    guard='\tif event is InputEventMouseButton and get_tree().root.has_node("BuckshotSolverOverlay") and get_tree().root.get_node("BuckshotSolverOverlay").blocks_game_pointer(): return\n'
    result['InteractionManager.gd']=code.replace(anchor,anchor+guard,1)
    code=(src/'ShellSpawner.gd').read_text(encoding='utf8')
    anchor='func SpawnShells(numberOfShells : int, numberOfLives : int, numberOfBlanks : int, shufflingArray : bool):\n'
    assert anchor in code
    result['ShellSpawner.gd']=code.replace(anchor,anchor+notify('\t','load','[numberOfLives,numberOfBlanks]'),1)
    code=(src/'ShellEjectManager.gd').read_text(encoding='utf8')
    anchor='\tshellSpawner.sequenceArray.remove_at(0)'
    result['ShellEjectManager.gd']=code.replace(anchor,notify('\t','pop','[shellSpawner.sequenceArray[0]]')+anchor)
    code=(src/'ShellExamine.gd').read_text(encoding='utf8')
    anchor='\tvar shellState = shellSpawner.sequenceArray[0]\n'
    result['ShellExamine.gd']=code.replace(anchor,anchor+notify('\t','reveal','[0,shellState]'),1)
    code=(src/'BurnerPhone.gd').read_text(encoding='utf8')
    anchor='\t\tif(randindex == 8 or randindex == 7): randindex -= 1\n'
    result['BurnerPhone.gd']=code.replace(anchor,anchor+notify('\t\t','reveal','[randindex,sequence[randindex]]'),1)
    code=(src/'ItemInteraction.gd').read_text(encoding='utf8')
    anchor='\t\t\telse: roundManager.shellSpawner.sequenceArray[0] = "live"\n'
    assert anchor in code
    result['ItemInteraction.gd']=code.replace(anchor,anchor+notify('\t\t\t','flip','[]'),1)
    code=(src/'DealerIntelligence.gd').read_text(encoding='utf8')
    anchor='\t\t\troundManager.shellSpawner.sequenceArray[0] = "live"\n'
    assert anchor in code
    result['DealerIntelligence.gd']=code.replace(anchor,anchor+notify('\t\t\t','flip','[]'),1)
    anchor='\t\t\tdealerWantsToUse = "burner phone"\n'
    assert anchor in result['DealerIntelligence.gd']
    result['DealerIntelligence.gd']=result['DealerIntelligence.gd'].replace(anchor,anchor+notify('\t\t\t','dealer_phone','[len]'),1)
    for name,anchor,event,args in [
        ('DealerIntelligence.gd','func BeginDealerTurn():\n','dealer_turn','[]'),
        ('ShotgunShooting.gd','func Shoot(who : String):\n','player_shoot','[who]'),
        ('DealerIntelligence.gd','func Shoot(who : String):\n','dealer_shoot','[who]'),
        ('ItemInteraction.gd','func PickupItemFromTable(itemParent : Node3D, passedItemName : String):\n','player_item','[passedItemName,stealing]'),
        ('HandManager.gd','func PickupItemFromTable(itemName : String):\n','dealer_item','[itemName,stealing]'),
        ('ItemManager.gd','func RevertItemSteal_Timeout():\n','player_cancel','[]'),
        ('ItemManager.gd','func SetupItemClear():\n','clear_items','[]'),
    ]:
        code=result.get(name,(src/name).read_text(encoding='utf8'))
        assert anchor in code,(name,anchor)
        result[name]=code.replace(anchor,anchor+notify('\t',event,args),1)
    code=result['ItemManager.gd']
    anchor='\tinteraction_intake.interactionAllowed = true\n\tpass\n\nfunc EndItemGrabbing():'
    auto_start='''\tinteraction_intake.interactionAllowed = true
\tvar solver_overlay = get_tree().root.get_node_or_null("BuckshotSolverOverlay")
\tif solver_overlay != null and solver_overlay.is_full_auto(): SolverAutoDistribute()
\tpass

var solver_auto_distributing = false
func SolverAutoDistribute():
\tif solver_auto_distributing or !interaction_intake.interactionAllowed: return
\tsolver_auto_distributing = true
\twhile interaction_intake.interactionAllowed:
\t\tvar solver_overlay = get_tree().root.get_node_or_null("BuckshotSolverOverlay")
\t\tif solver_overlay == null or !solver_overlay.is_full_auto(): break
\t\tvar grabbed_before = numberOfItemsGrabbed
\t\tawait GrabItem()
\t\tif numberOfItemsGrabbed == grabbed_before:
\t\t\twhile !interaction_intake.interactionAllowed:
\t\t\t\tawait get_tree().create_timer(.1, false).timeout
\t\t\tcontinue
\t\tif numberOfOccupiedGrids >= gridOccupiedArray.size(): break
\t\tvar free_grid = -1
\t\tfor i in range(gridOccupiedArray.size()):
\t\t\tif !gridOccupiedArray[i]:
\t\t\t\tfree_grid = i
\t\t\t\tbreak
\t\tif free_grid < 0:
\t\t\tawait EndItemGrabbing()
\t\t\tbreak
\t\tawait PlaceDownItem(free_grid)
\tsolver_auto_distributing = false

func EndItemGrabbing():'''
    assert anchor in code
    result['ItemManager.gd']=code.replace(anchor,auto_start,1)
    return {'res://scripts/'+name:code.encode('utf8') for name,code in result.items()}

def build():
    """Use only the installation owned by the person running this build."""
    import tempfile
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable game compatibility checks.")
    original=resolve_game_exe().resolve()
    folder=ROOT/'runtime'
    folder.mkdir(exist_ok=True)
    target=folder/'BuckshotSolver-offline.exe'
    if original == target.resolve():
        raise ValueError('Select the unmodified game in the Steam library.')
    dll=original.parent/'steam_api64.dll'
    if not dll.is_file():raise FileNotFoundError(dll)
    stamp=folder/'local-build.sha256'
    key=hashlib.sha256((str(ROOT)+str(original)+str(original.stat().st_mtime_ns)+
                        str(original.stat().st_size)+str(dll.stat().st_mtime_ns)).encode()+Path(__file__).read_bytes()).hexdigest()
    if (stamp.exists() and target.is_file() and (folder/dll.name).exists()
            and stamp.read_text() == key):
        return target
    print(f"BuckshotSolver {__version__} | Building an offline copy from your Steam installation...",flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp, original.open('rb') as f:
        tmp=Path(temp)
        f.seek(-12,2)
        size,magic=struct.unpack('<Q4s',f.read(12))
        assert magic==b'GDPC'
        start=original.stat().st_size-12-size
        f.seek(start)
        magic,ver,major,minor,patch,flags,base=struct.unpack('<4sIIIIIQ',f.read(32))
        assert magic==b'GDPC' and ver==2 and not flags&1 and (major,minor)==(4,1)
        if flags&2:base+=start
        f.read(64)
        count,=struct.unpack('<I',f.read(4))
        offsets={}
        for _ in range(count):
            n,=struct.unpack('<I',f.read(4))
            name=f.read(n).rstrip(b'\0').decode()
            pos=f.tell()
            off,length,digest,eflags=struct.unpack('<QQ16sI',f.read(36))
            if re.fullmatch(r'res://scripts/[a-zA-Z0-9_-]+\.gd',name):
                offsets[name]=(pos,off+base,length,digest,eflags)
        for name,(_,off,length,digest,eflags) in offsets.items():
            assert not eflags&1
            f.seek(off)
            body=f.read(length)
            assert len(body)==length and hashlib.md5(body).digest()==digest
            (tmp/Path(name).name).write_bytes(body)
        replacements=patches(tmp)
        data=(tmp/'GlobalVariables.gd').read_text(encoding='utf8')
        assert data.count('var using_steam = true')==1
        replacements['res://scripts/GlobalVariables.gd']=data.replace('var using_steam = true','var using_steam = false').encode()
        data=(tmp/'Steam.gd').read_text(encoding='utf8')
        replacements['res://scripts/Steam.gd']=(data[:data.index('func _ready():')]+'func _ready():\n\tset_process(false)\n\nfunc InitializeSteam():\n\tpass\n').encode()
        assert set(replacements)<=set(offsets)
        local=tmp/'local.exe'
        shutil.copyfile(original,local)
        with local.open('r+b') as out:
            out.truncate(original.stat().st_size-12)
            for name,data in replacements.items():
                out.seek(0,2)
                off=out.tell()
                out.write(data)
                out.seek(offsets[name][0])
                out.write(struct.pack('<QQ',off-base,len(data)))
                out.write(hashlib.md5(data).digest())
            out.seek(0,2)
            out.write(struct.pack('<Q4s',out.tell()-start,b'GDPC'))
        shutil.copyfile(dll,tmp/dll.name)
        os.replace(tmp/dll.name,folder/dll.name)
        os.replace(local,target)
    stamp.write_text(key)
    return target

if __name__=='__main__':
    print(build())
