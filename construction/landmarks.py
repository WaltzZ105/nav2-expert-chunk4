"""Conservative, fully consumed English arrival phrases and named MP3D entities."""
import re

# Exact category names and explicit synonyms. A nearby unrelated object cannot substitute.
NAMES = {
 'sink':'sink|washbasin|wash basin|basin', 'bed':'bed', 'sofa':'sofa|couch|settee',
 'chair':'chair|armchair|arm chair|dining chair|desk chair|office chair',
 'table':'table|dining table|coffee table|side table|end table', 'desk':'desk',
 'toilet':'toilet|commode', 'bathtub':'bathtub|bath tub|tub', 'shower':'shower|shower stall',
 'mirror':'mirror', 'window':'window', 'door':'door|doorway|door frame|doorframe',
 'fridge':'fridge|refrigerator', 'oven':'oven', 'stove':'stove|cooktop', 'island':'kitchen island|island',
 'counter':'counter|countertop|kitchen counter', 'cabinet':'cabinet|cupboard',
 'shelf':'shelf|shelves|bookshelf|bookcase', 'fireplace':'fireplace|fire place',
 'television':'television|tv', 'piano':'piano', 'lamp':'lamp|floor lamp',
 'bench':'bench', 'stool':'stool|bar stool', 'plant':'plant|potted plant',
 'painting':'painting|picture|wall art', 'rug':'rug|carpet', 'dresser':'dresser',
 'pool table':'pool table|billiard table|billiards table', 'stairs':'stairs|staircase|stairway|steps',
 'railing':'rail|railing|banister|handrail', 'column':'pillar|column',
 'washing machine':'washing machine|washer', 'dishwasher':'dishwasher',
 'chandelier':'chandelier', 'fountain':'fountain', 'statue':'statue|sculpture',
 'pool':'pool|swimming pool', 'grill':'grill|barbecue', 'treadmill':'treadmill',
 'wall':'wall','curtain':'curtain','vase':'vase','ottoman':'ottoman|footstool',
 'entry mat':'doormat|door mat|entry mat','microwave':'microwave','clock':'clock',
}
ROOMS={'bedroom':'bedroom|bed room','bathroom':'bathroom|restroom|washroom|wash room',
       'kitchen':'kitchen','dining room':'dining room|dining area','living room':'living room|living area',
       'office':'office','hallway':'hallway|hall|corridor','garage':'garage','balcony':'balcony',
       'closet':'closet','family room':'family room','workout room':'gym|workout room','entry':'entryway|foyer'}
VOC={n:k for k,v in NAMES.items() for n in v.split('|')}
RVOC={n:k for k,v in ROOMS.items() for n in v.split('|')}
EXTRA={'door':['door frame','doorway'], 'bed':['bed frame'], 'stairs':['stair','staircase','step','steps','staircase step'], 'television':['tv monitor','tv screen','tv'], 'plant':['indoor plant','potted plant'], 'table':['dining table','coffee table','end table','side table'], 'lamp':['floor lamp','table lamp'],'painting':['picture','framed picture'],'railing':['hand rail','stair railing'],'shelf':['book shelf','bookshelf'],'pool table':['billiard table']}
def matches(name,target,noun):
    name=name.strip().lower()
    # Retain noun specificity for subclasses ("coffee table" cannot match an arbitrary table).
    sub={'coffee table','dining table','side table','end table','dining chair','office chair','desk chair','floor lamp','bookshelf','bookcase','shower stall','kitchen island'}
    if noun in sub:
        if noun in ('bookshelf','bookcase'):return name in ('bookshelf','book shelf','bookcase')
        return name in (noun,'island') if noun=='kitchen island' else name==noun
    return name in set(NAMES.get(target,target).split('|'))|set(EXTRA.get(target,[]))

DONE=r"(?:and |then |now |once there |and then )?(?:you(?:'re| are| have)? (?:done|finished|arrived|reached (?:your|the) (?:goal|destination|end point))|(?:this|that|it) (?:is|will be|would be) (?:your|the) (?:goal|destination|end point|final destination)|(?:stop|wait|stand)(?: there| here)?|that(?:'s| is) (?:it|all))"
ART=r"(?:(?:the|a|an|this|that|your) )?"
OBJECT=r"(?:right |directly |just )?(?P<rel>in front of|next to|infront of|beside|near|by|at|facing(?: toward[s]?)?|looking (?:at|toward[s]?)|up to|toward[s]?|to) "+ART+r"(?P<noun>[a-z ]+)"
INROOM=r"(?P<rel>inside(?: of)?|in|into|enter|entering) "+ART+r"(?P<noun>[a-z ]+)"
VERB=r"(?:stop(?:ping)?|wait(?:ing)?|stand(?:ing)?|stay|walk|go|move|proceed|turn|end up|end|finish|look|face)"
def parse(text):
    s=text.lower().replace('’',"'").replace('-',' ')
    s=re.sub(r'\s+',' ',s).strip(' .!?')
    s=re.sub(r'\b(?:end point|ending point)\b','end point',s)
    for _ in range(4):
        prev=s
        s=re.sub(r"(?:[.,;!?] *| +)"+DONE+r"[ .,!]*$","",s).strip(' ,;.!')
        if prev==s:break
    tail=re.split(r'[.!?;]',s)[-1].strip(' ,')
    # Reject unresolved modifiers. Only accept a complete expression ending at the end of the arrival clause.
    # An explicit stop/stand clause has precedence over any nested prepositional phrase.
    marks=list(re.finditer(r'\b(?:stop|wait|stand|standing|stopping|waiting|ended up|you are now|you will be|you are)\b',tail))
    part=tail[marks[-1].end():].strip(' ,') if marks else tail
    part=re.sub(r'^(?:right |directly |just |now )+','',part)
    verbs=list(re.finditer(r'\b'+VERB+r'\b',part))
    if not marks and verbs:
        last=verbs[-1]
        if last.group()=='face':part='facing '+part[last.end():].strip()
        elif last.group()=='look':part='looking '+part[last.end():].strip()
        else:part=part[last.end():].strip()
    elif not marks and re.match(r'^(?:turn |walk |go )',part):return None
    part=part.strip(' ,')
    if not part:return None
    for form,types,kind in [(OBJECT,VOC,'object'),(INROOM,RVOC,'room')]:
        m=re.fullmatch(form,part)
        if m and m['noun'] in types:
            return dict(kind=kind,target=types[m['noun']],noun=m['noun'],relation=m['rel'],clause=part)
    return None

COLORS='white black brown red blue green gray grey yellow purple orange pink beige'.split()
COLORS_RE='|'.join(COLORS)
FURN=dict(VOC,**RVOC)
NOUNS='|'.join(re.escape(k) for k in sorted(FURN,key=len,reverse=True))
ENTITY=re.compile(r'(?:(?:the|this|that|a|an|your|some) )?(?:(?P<color>'+COLORS_RE+r') )?(?P<noun>'+NOUNS+r')s?\b')
ARRIVAL=re.compile(r"(?:,?\s*(?:and|then|now|so)?\s*(?:at (?:that|this) point )?(?:(?:you(?:'re| are| have| will be)?|we(?:'re| are| have)?) (?:all )?(?:done|finished|arrived(?: at (?:the|your) destination)?|reached (?:the|your) (?:destination|goal|end point))|(?:this|that|it|here|there) (?:is|will be|would be) (?:the|your) (?:final |end |ending |stop )?(?:point|destination|goal|location)|which is (?:the|your) (?:end point|destination)|(?:stop|wait|stand)(?: right)?(?: there| here)?|thank you|that's it))$")
REL=re.compile(r'^(?:(?:right|directly|just|immediately|straight) )*(in front of|infront of|next to|beside|near|by|at|up to|in between|between|facing(?: towards?)?|looking (?:at|towards?)|on|inside of|inside|in|into|towards?|to|under|underneath)\s+')
def piece(text):
    text=text.strip(' ,')
    # Leading action text is consumed only when the remainder is an explicit target phrase.
    text=re.sub(r"^(?:(?:and|then|now|please|just|finally|again|continue to|you (?:should|can|will|need to|are|will be)|you're|you'll|you are now|once you are|once you're|when you are|when you're) )+",'',text)
    text=re.sub(r'^(?:come to a stop|stop walking|stop moving|stop|wait|stand|standing|stopping|walk(?: straight)?(?: forward)?|go(?: straight)?(?: forward)?|move(?: forward)?|proceed|remain|stay|end up|be|head|continue|turn (?:left|right) to face)\b *','',text)
    text=re.sub(r'^enter(?:ing)? ','into ',text)
    text=re.sub(r'^face ','facing ',text)
    match=REL.match(text)
    if not match:return None
    rel=match[1];text=text[match.end():]
    m=ENTITY.fullmatch(text)
    if not m:return None
    noun=m['noun'];kind='room' if noun in RVOC else 'object'
    if kind=='room' and (m['color'] or rel not in ('in','into','inside','inside of')):return None
    if rel in ('between','in between','under','underneath'):return None
    if kind=='object' and rel in ('in','into','inside','inside of') and FURN[noun] not in ('door','shower','stairs'):return None
    return dict(kind=kind,target=FURN[noun],noun=noun,relation=rel,color=m['color'],clause=text)
def parse_targets(text):
    s=' '.join(text.lower().replace('’',"'").replace('-',' ').split()).strip('.,!?; ')
    for _ in range(8):
        prev=s;s=ARRIVAL.sub('',s).strip('.,!?; ')
        if prev==s:break
    chunks=[x.strip() for x in re.split(r'[.!?;]',s) if x.strip()]
    if not chunks:return []
    tail=chunks[-1]
    # Multiple explicitly linked endpoint requirements are checked together.
    split=re.split(r',\s*|\s+and\s+(?=(?:then )?(?:stop|wait|stand|face|look|you|turn))|\s+(?=facing\b)',tail)
    parts=[a.strip() for a in split if a.strip()]
    req=[]
    for i,part in enumerate(reversed(parts)):
        p=piece(part)
        if not p:
            if not req:return []
            # If the unparsed portion contains another arrival requirement, do not drop it.
            if re.search(r'\b(?:stop|wait|stand|standing|facing|beside|next to|in front of)\b',part):return []
            break
        req.insert(0,p)
    if not req:
        p=parse(text)
        if p:req=[dict(p,color=None)]
    return req

# Standalone final position / orientation descriptions in RxR and explicit stop clauses
# in R2R. Preserve unresolved qualifiers by refusing partial noun-phrase matches.
def final_targets(text):
    s=' '.join(text.lower().replace('’',"'").replace('-',' ').split()).strip(' .,!?;')
    for _ in range(8):
        prev=s
        s=ARRIVAL.sub('',s).strip('.,!?; ')
        s=re.sub(r"(?:,? *(?:and |then )?)(?:you (?:can|should) stop(?: here| there)?|you are at (?:your|the) destination|that is where you (?:stop|end)|and you will be done|and stop there|where you (?:stop|will stop)|which is (?:your|the) (?:final )?(?:stop|goal|destination))$",'',s).strip(' .,!?;')
        if prev==s:break
    chunks=[c.strip() for c in re.split(r'[.!?;]',s) if c.strip()]
    if not chunks:return []
    tail=chunks[-1]
    # Split off transit before an explicitly identified arrival, retaining all
    # material after the arrival cue so an unexplained final object cannot disappear.
    hits=list(re.finditer(r"\b(?:stop|wait|stand|standing|you(?:'ll| will) (?:be|see)|you are now|you(?:'re| are) (?:now )?(?=facing|in front|beside|next to)|you(?:'ll| will) find yourself|you should be|you end up|you will end up)\b",tail))
    if hits:
        last=hits[-1]
        earlier=tail[:last.start()]
        if not re.search(r'\b(?:stop|wait|stand|standing|facing)\s+(?:at|near|by|in|next|the)\b',earlier):
            rest=tail[last.end():].strip(' ,')
            s='stop '+rest
    q=parse_targets(s)
    if q:return q
    s=s.split('.')[-1].strip(' ,')
    s=re.sub(r"^(?:(?:and|then|now|you will see|you can see|you see|there is|there will be|stop when you see|stop when you reach|stop once you reach|stop as soon as you see|walk until you reach|walk until you see|you will come to|you should see|you should now see|you will be seeing|stop when you are|you are) )+",'',s)
    m=re.fullmatch(r"("+ENTITY.pattern+r") (?:is |will be |should be )?(?P<side>in front of you|directly in front of you|to your left|on your left|to your right|on your right)",s)
    if m and m['noun'] in VOC:return [dict(kind='object',target=VOC[m['noun']],noun=m['noun'],relation=m['side'],color=m['color'],clause=s)]
    return []
