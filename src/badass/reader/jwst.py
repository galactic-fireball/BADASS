from astropy.io import fits
import astropy.units as u
import pathlib
from scipy import interpolate

import spark.constants as sc
from spark.utils import to_rest

from badass.reader import BadassReader, LogRebinReader

inst_data_dir = pathlib.Path(__file__).resolve().parent.joinpath('instrument_data')


def interp_dispersion(data_file, wave_array, wave_unit=u.um):
    hdu = fits.open(data_file)
    wave_um = (wave_array*wave_unit).to(u.um)

    interp_func = interpolate.interp1d(hdu[1].data['WAVELENGTH']*u.um, hdu[1].data['R'], bounds_error=False, fill_value='extrapolate')
    hdu.close()

    disp = (wave_um / interp_func(wave_um)).to(wave_unit).value / 2.355
    return disp


class NIRSpecReader(LogRebinReader):

    FILT_GRAT = {
        '100': '140',
        '170': '235',
        '290': '395',
    }

    @staticmethod
    def get_dispersion_file(instrument, io_cfg):
        grating = instrument.grating
        if grating is None:

            filt = instrument.filter
            if filt is None:
                filt = io_cfg.filter
                if filt is None:
                    return None

            grating = FILT_GRAT[filt]
            disperser = io_cfg.disperser
            if disperser is None:
                return None

            grating += disperser
            if not grating[0] in ['g','G']:
                grating = 'g' + grating

        inst_data_file = inst_data_dir.joinpath('nirspec', 'jwst_nirspec_%s_disp.fits'%(grating.lower()))
        if not inst_data_dir.exists():
            return None
        return inst_data_file


    @classmethod
    def get_inst_disp(cls, ctx):
        inst_data_file = cls.get_dispersion_file(ctx.source.target.instrument, ctx.cfg.io)
        if inst_data_file is None:
            # TODO: possible to still do some fitting?
            raise Exception('Could not find dispersion file!')

        return to_rest(interp_dispersion(inst_data_file, ctx.obs_wave, wave_unit=sc.WAVE_UNIT_AA), z=ctx.source.target.z)


BadassReader._registry['nirspec'] = NIRSpecReader
BadassReader._registry['nirspec_ifu'] = NIRSpecReader


class MIRIReader(LogRebinReader):

    inst_data_file = inst_data_dir.joinpath('miri', 'MIRI_INST_DATA_FULL.fits')

    @classmethod
    def get_inst_disp(cls, ctx):
        return to_rest(interp_dispersion(cls.inst_data_file, ctx.obs_wave, wave_unit=sc.WAVE_UNIT_AA), z=ctx.source.target.z)

BadassReader._registry['miri'] = MIRIReader
BadassReader._registry['miri_mrs'] = MIRIReader




