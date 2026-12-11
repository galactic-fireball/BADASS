import astropy.units as u

NeIV_2424 = {'name': 'NeIV_2424', 'center': 2424.403,}
MgV_2782 = {'name': 'MgV_2782', 'center': 2782.700,}
MgV_2928 = {'name': 'MgV_2928', 'center': 2928.000,}
NeV_3346 = {'name': 'NeV_3346', 'center': 3346.783,}
NeV_3426 = {'name': 'NeV_3426', 'center': 3426.863,}# 'disp': 'NeV_3346_DISP', 'voff': 'NeV_3346_VOFF',}
FeVII_3759 = {'name': 'FeVII_3759', 'center': 3758.920,}
FeV_3839 = {'name': 'FeV_3839', 'center': 3839.270,}
NeIII_3869 = {'name': 'NeIII_3869', 'center': 3869.857,}
FeV_3891 = {'name': 'FeV_3891', 'center': 3891.280,}
NeIII_3968 = {'name': 'NeIII_3968', 'center': 3968.593, 'disp': 'NeIII_3869_DISP', 'voff': 'NeIII_3869_VOFF',}
FeV_4181 = {'name': 'FeV_4181', 'center': 4180.600,}
FeVII_4893 = {'name': 'FeVII_4893', 'center': 4893.370,}
FeVI_5146 = {'name': 'FeVI_5146', 'center': 5145.750,}
FeVII_5159 = {'name': 'FeVII_5159', 'center': 5158.890,}
FeVI_5176 = {'name': 'FeVI_5176', 'center': 5176.040,}
FeVII_5276 = {'name': 'FeVII_5276', 'center': 5276.380,}
FeXIV_5303 = {'name': 'FeXIV_5303', 'center': 5302.860,}
CaV_5309 = {'name': 'CaV_5309', 'center': 5309.110,}
FeVI_5335 = {'name': 'FeVI_5335', 'center': 5335.180,}
ArX_5533 = {'name': 'ArX_5533', 'center': 5533.265,}
FeVI_5638 = {'name': 'FeVI_5638', 'center': 5637.600, 'disp': 'FeVI_5677_DISP', 'voff': 'FeVI_5677_VOFF',}
FeVI_5677 = {'name': 'FeVI_5677', 'center': 5677.000,}
FeVII_5720 = {'name': 'FeVII_5720', 'center': 5720.700, 'disp': 'FeVII_6087_DISP', 'voff': 'FeVII_6087_VOFF',}
FeVII_6087 = {'name': 'FeVII_6087', 'center': 6087.000,}
FeX_6374 = {'name': 'FeX_6374', 'center': 6374.510, 'disp': 'NII_6585_DISP',}
SXII_7611 = {'name': 'SXII_7611', 'center': 7611.000,}
FeXI_7892 = {'name': 'FeXI_7892', 'center': 7891.800,}

SIVII_2_LAM = (2.48071*u.um).to_value(u.AA)
SIVII_2 = {'name': 'SIVII_2', 'center': SIVII_2_LAM,}

MGVIII_3_LAM = (3.02795*u.um).to_value(u.AA)
MGVIII_3 = {'name': 'MGVIII_3', 'center': MGVIII_3_LAM,}

MGIV_4_LAM = (4.48712*u.um).to_value(u.AA)
MGIV_4 = {'name': 'MGIV_4', 'center': MGIV_4_LAM,}

ARVI_4_LAM = (4.528*u.um).to_value(u.AA)
ARVI_4 = {'name': 'ARVI_4', 'center': ARVI_4_LAM,}

MGVII_5_LAM = (5.50177*u.um).to_value(u.AA)
MGVII_5 = {'name': 'MGVII_5', 'center': MGVII_5_LAM,}

MGV_5_LAM = (5.607*u.um).to_value(u.AA)
MGV_5 = {'name': 'MGV_5', 'center': MGV_5_LAM,}

NEVI_7_LAM = (7.64318*u.um).to_value(u.AA)
NEVI_7 = {'name': 'NEVI_7', 'center': NEVI_7_LAM,}

ARV_7_LAM = (7.89971*u.um).to_value(u.AA)
ARV_7 = {'name': 'ARV_7', 'center': ARV_7_LAM,}

NEV_14_LAM = (14.3228*u.um).to_value(u.AA)
NEV_14 = {'name': 'NEV_14', 'center': NEV_14_LAM,}

NEIII_15_LAM = (15.5509*u.um).to_value(u.AA)
NEIII_15 = {'name': 'NEIII_15', 'center': NEIII_15_LAM,}

__all__ = [key for key, val in globals().items() if not key.startswith('_') and isinstance(val,dict)]
