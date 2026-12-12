"""Audit literal arrival clauses against the stored evidence for every published STOP view."""
import re

from landmarks import ARRIVAL, COLORS, FURN
risk = "wooden|wood|glass|metal|marble|leather|striped|checkered|patterned|granite|brick|stone|tall|short|large|small|big|little|first|second|third|last|nearest|furthest|farthest|open|closed|double|single|round|square|leftmost|rightmost"

BOILERPLATE = re.compile(r"^(?:(?:and|so|now|then|okay) )*(?:(?:you(?:'re| are| have| will be)?|we(?:'re| are)?) (?:all )?(?:done|finished|arrived|reached (?:the|your) (?:goal|destination|end point))|(?:this|that|it|here|there) (?:is|will be|would be) (?:the|your) (?:final |end |ending |stop )?(?:location|destination|goal|point|end point)|(?:stop|wait|stand)(?: right)?(?: here| there)?|thank you|that's it)$")
STAND = re.compile(r"\b(?:stop|wait|stand|halt|stay|standing)\b")
FURN = dict(FURN, portrait="painting", portraits="painting")
ENTITY = re.compile(r"\b("+"|".join(map(re.escape,sorted(FURN,key=len,reverse=True)))+r")(?:es|s)?\b")
TRAVEL = re.compile(r"\b(?:walk|step|move|continue|go|turn|pass|cross|proceed|head|take a|enter|exit|leave)\b")
MOD = re.compile(r"\b("+risk+r"|opened|closed|shut)\s+(?:(?:"+"|".join(COLORS)+r") )?$")
def arrival(text):
    s=" ".join(text.lower().replace("’","'").replace("-"," ").split())
    parts=[p.strip(" ,") for p in re.split(r"[.!?;]",s) if p.strip(" ,")]
    while parts and BOILERPLATE.fullmatch(parts[-1]):
        parts.pop()
    if not parts:return ""
    s=parts[-1]
    for _ in range(5):
        tail=ARRIVAL.sub("",s).strip(" ,")
        if tail==s:break
        s=tail
    for hit in reversed(list(STAND.finditer(s))):
        before=s[:hit.start()]
        after=s[hit.end():].strip(" ,")
        if after and TRAVEL.search(before) and not STAND.search(before) and not re.search(r"\b(?:while|facing|beside|next to)\b",before.split(",")[-1]):
            s=after
            break
    # Arrival clauses following movement in the same sentence.
    parts=re.split(r",\s*(?:and |then |now )?|\s+and then\s+",s)
    for i in range(len(parts)-2,-1,-1):
        if TRAVEL.search(parts[i]) and not STAND.search(parts[i]) and any(ENTITY.search(p) for p in parts[i+1:]):
            parts=parts[i+1:]
            break
    return ", ".join(parts)
def issue(instruction,reqs,proofs):
    clause=arrival(instruction)
    for m in ENTITY.finditer(clause):
        name=m[1];canonical=FURN[name]
        indices=[i for i,q in enumerate(reqs) if q['target']==canonical or q['noun']==name or q['target'].endswith(" "+name)]
        if not indices:return "additional_arrival_landmark_unverified"
        before=clause[:m.start()].rstrip();after=clause[m.end():].lstrip(" ,")
        mod=MOD.search(before+" ")
        color=re.search(r"\b("+"|".join(COLORS)+r")$",before)
        if mod and not any(mod[1] in q['target'].split() or mod[1] in q['noun'].split() for q in (reqs[i] for i in indices)):
            return "arrival_landmark_modifier_unverified"
        if color and not any(reqs[i].get('color')==color[1] for i in indices):
            return "arrival_landmark_color_unverified"
        if re.search(r"\b(?:end|edge|middle|center|centre|far side|other side) of (?:the|a)$",before):
            return "arrival_landmark_position_unverified"
        side=re.match(r"(?:(?:which |that )?(?:is |will be )?)?(?:on|at|to) (?:your|the) (left|right)\b",after)
        if not side:side=re.search(r"\b(?:on|to) (?:your|the) (left|right)(?: side)?(?: you (?:can |will )?(?:find|see))? (?:a|the)$",before)
        facing=bool(re.match(r"(?:(?:which |that )?(?:is |will be )?)?(?:directly )?in front of you\b",after) or re.search(r"\b(?:facing|looking at)(?: towards?)? (?:the|a)$",before))
        if side or facing:
            def right_bearing(p):
                x=p['center_x']
                return (x<=.48 if side[1]=='left' else x>=.52) if side else .23<=x<=.77
            if not all(any(right_bearing(view[i]) for i in indices) for view in proofs):
                return "arrival_landmark_bearing_unverified"
    return None
