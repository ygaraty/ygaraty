"""One placement comparison, rebuilt from plot-data.json; requires matplotlib."""
import json
import math
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
# Actual ygaraty.com CSS variables, fetched 2026-12-04.
def oklch(lightness, chroma, hue):
    a = chroma * math.cos(math.radians(hue))
    b = chroma * math.sin(math.radians(hue))
    l = (lightness + .3963377774*a + .2158037573*b)**3
    m = (lightness - .1055613458*a - .0638541728*b)**3
    s = (lightness - .0894841775*a - 1.291485548*b)**3
    linear = [4.0767416621*l - 3.3077115913*m + .2309699292*s,
              -1.2684380046*l + 2.6097574011*m - .3413193965*s,
              -.0041960863*l - .7034186147*m + 1.707614701*s]
    def encode(v):
        v = max(0, min(1, v))
        return 12.92*v if v <= .0031308 else 1.055*v**(1/2.4)-.055
    return tuple(encode(v) for v in linear)
BG=oklch(.965,.014,85); TEXT=oklch(.20,.012,60)
MUTED=oklch(.47,.02,60); SOFT=oklch(.92,.022,85)
FOREST=oklch(.42,.07,150); TERRA=oklch(.58,.15,40)
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':TEXT,
 'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':TEXT,'svg.fonttype':'none'})
serif='DejaVu Serif'
font=Path('/System/Library/Fonts/Supplemental/Georgia.ttf')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    serif=font_manager.FontProperties(fname=str(font)).get_name()
rows=json.loads((ROOT/'plot-data.json').read_text())
fig=plt.figure(figsize=(16,10.5),facecolor=BG)
fig.text(.065,.95,'YGARATY  /  OPEN RESEARCH',fontsize=12,weight='bold',color=FOREST)
fig.text(.065,.893,'Layer placement changes the wait.',fontsize=32,fontfamily=serif)
fig.text(.065,.849,'Qwen4-35B-A3B · Q4_K_M · Radeon 680M + Apple M5 · Wi-Fi only',fontsize=14,color=MUTED)
fig.text(.065,.786,'ONE METRIC: WORKLOAD COMPLETION TIME',fontsize=11,weight='bold',color=FOREST)
fig.text(.065,.751,'Lower is better. One reply per chat; two-chat bars finish only when both replies are ready.',fontsize=12,color=MUTED)
ax=fig.add_axes([.235,.255,.66,.42],facecolor=BG)
positions={(16,1):6.5,(20,1):5.15,(24,1):3.8,(24,2):3.05,(28,1):1.6,(28,2):.85}
for row in rows:
    y=positions[(row['split'],row['chats'])]
    vals={k:statistics.mean(t[k] for t in row['trials']) for k in ['linux','m5','other','total']}
    left=0
    for k,color in [('linux',FOREST),('m5',TERRA),('other',SOFT)]:
        ax.barh(y,vals[k],left=left,height=.48,color=color,zorder=3)
        left+=vals[k]
    for i,t in enumerate(row['trials']):
        ax.plot([t['total'],t['total']],[y-.09+i*.18-.045,y-.09+i*.18+.045],color=TEXT,lw=1.1,zorder=5)
    ax.text(vals['total']+.65,y,f"{vals['total']:.2f} s",va='center',fontsize=13,weight='bold')
    ax.text(-.6,y,'1 chat' if row['chats']==1 else '2 chats',ha='right',va='center',fontsize=11,color=MUTED)
for split,y in [(16,6.5),(20,5.15),(24,3.425),(28,1.225)]:
    ax.text(-8.1,y,f'{split} / {40-split}',va='center',fontsize=17,weight='bold',color=FOREST if split==28 else TEXT)
    if split in [16,20]:
        ax.text(0,y-.48,'Two chats not tested',fontsize=9,color=MUTED)
ax.text(-8.1,7.15,'LAYERS\nLinux / M5',fontsize=10,color=MUTED,linespacing=1.5)
ax.set_xlim(0,46);ax.set_ylim(.05,7.2);ax.set_xticks([0,10,20,30,40]);ax.set_yticks([])
ax.tick_params(axis='x',length=0,labelsize=11,pad=10)
ax.set_xlabel('Seconds to finish the workload',fontsize=11,labelpad=11)
ax.xaxis.grid(True,color=SOFT,lw=1,zorder=0)
for sp in ax.spines.values():sp.set_visible(False)
fig.legend(handles=[Patch(facecolor=FOREST,label='Linux stage'),Patch(facecolor=TERRA,label='M5 stage'),Patch(facecolor=SOFT,label='Startup, network & other')],loc='upper left',bbox_to_anchor=(.227,.727),ncol=3,frameon=False,fontsize=11,columnspacing=2)
fig.text(.065,.169,'28 / 12',fontsize=23,fontfamily=serif,color=FOREST)
fig.text(.196,.175,'Fastest tested placement for both one chat and two concurrent chats.',fontsize=14,weight='bold')
fig.text(.065,.118,'Means of 2 trials · end ticks show individual trials · 30-token prompt → 8-token reply per chat · correctness passed',fontsize=10.5,color=MUTED)
fig.text(.065,.082,'Segments show elapsed stage time, not GPU busy time. For two chats, stage times follow the longer-running request;',fontsize=10,color=MUTED)
fig.text(.065,.058,'the remaining segment completes the pair’s measured wall time. Two independent worker pairs; duplicated weights and caches.',fontsize=10,color=MUTED)
fig.text(.935,.025,'ygaraty.com  ·  2026-12-04',fontsize=10,color=MUTED,ha='right')
for ext in ['png','svg']:
    fig.savefig(ROOT/f'placement-comparison.{ext}',dpi=180,facecolor=BG)
plt.close(fig)

# Matplotlib emits trailing spaces in SVG paths; keep repository exports clean.
svg = ROOT / "placement-comparison.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
