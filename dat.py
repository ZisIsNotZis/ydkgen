from sqlite3 import connect
from os import path
from util import pack
CARDS: dict[int, tuple[int, ...]] = {id: (
    max(atk, 0),
    0 if type & 0x4000000 else max(Def, 0),
    level & 15,
    level >> 24,
    len(name),
    len(desc),
    len(_ := path.exists(
        _ := f'script/c{alias or id}.lua') and open(_).read() or ''),
    *pack(
        (ot-(ot > 0x4)*0x4, 3),
        (*map(float, (setcode & 0xfff, setcode >> 16 & 0xfff,
         setcode >> 32 & 0xfff, setcode >> 48 & 0xfff)), 475),
        ((setcode >> 12 | setcode >> 28 | setcode >> 44 | setcode >> 60) & 0xf, 4),
        (type, 27),
        (category % (1 << 32), 32),
        (Def-(Def > 0x10)*0x10 if type & 0x4000000 else 0, 8),
        (sum((j in name) << i for i, j in enumerate(
            '- 星者魔生之战王光兽火灵剑人神骑女大天机士物子龙黑的·')), 28),
        (sum((j in desc) << i for i, j in enumerate(
            '手把·攻「表方对时有不存个那果外为次墓在地坏殊从名特组用击破')), 30),
        (sum((j in _) << i for i, j in enumerate(
            'not GetLocationCount IsType IsLocation IsExistingMatchingCard IsFaceup tc target EFFECT_FLAG_CARD_TARGET false filter true POS_FACEUP '
            'SetValue LOCATION_GRAVE LOCATION_HAND REASON_EFFECT e3 EVENT_FREE_CHAIN SetReset EFFECT_TYPE_SINGLE EFFECT_TYPE_TRIGGER_O Card EFFECT_TYPE_ACTIVATE '
            'CATEGORY_SPECIAL_SUMMON SetCondition SetCost SetCountLimit SelectMatchingCard EFFECT_TYPE_FIELD GetCount IsRelateToEffect IsSetCard'.split()
        )), 33),
    ),
    race.bit_length(),
    attribute.bit_length(),
    name,
    bool(type & 0x4802040),
    alias or id,
)for id, ot, alias, setcode, type, atk, Def, level, race, attribute, category, name, desc in connect('cards.cdb').execute('select datas.*,name,desc from datas join texts on datas.id=texts.id')}
CARDS[0] = (0,)*22
LFS = {int(i): int(j)for i in open('lflist.conf').read().split(
    '!')[1].split('\n')if '-' in i for i, j in [i.split()[:2]]}
