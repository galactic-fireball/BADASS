import numpy as np
import pathlib

from spark.io import load_spectral_product
from spark.io.models import SparkSpec
from spark.utils import to_rest

from badass.utils.logger import LogObjMixin
from badass.utils.utils import log_rebin


class BadassReader(LogObjMixin):
    _registry: dict = {}
    flux_norm = 1.0


    @classmethod
    def get_inst_disp(cls, ctx):
        return None


    @classmethod
    def get_velscale(cls, ctx):
        return 0.0


    @classmethod
    def parse(cls, input_data, cfg):
        source = load_spectral_product(input_data, cfg.io.infmt)
        source.reader = cls
        return source


    @classmethod
    def from_format(cls, input_data, cfg):
        fmt = cfg.io.infmt.lower()
        reader_cls = BadassReader._registry.get(fmt, cls)
        return reader_cls.parse(input_data, cfg)


    @classmethod
    def from_dict(cls, input_data, cfg):
        # TODO: should have a general dict handler instead of depending on the readers
        return cls.from_format(input_data, cfg)


    @classmethod
    def from_path(cls, _path, cfg, filter=None):
        # TODO: implement support to filter different types
        #       of files from the supplied directory

        path = pathlib.Path(_path)
        if not path.exists():
            raise Exception('Unable to find input path: %s' % str(path))

        if path.is_file():
            return cls.from_format(path, cfg)

        inputs = []
        # TODO: add search string option and recursion option
        for infile in path.glob('*'):
            # TODO: support recursion into subdirs?
            if not infile.is_file():
                continue

            ret = cls.from_format(infile, cfg)
            inputs.extend(ret if isinstance(ret, list) else [ret])
        return inputs


    @classmethod
    def read_inputs(cls, input_data, cfg):
        # TODO: from_previous_run
        if isinstance(input_data, SparkSpec):
            return cls.from_spark(input_data, cfg)

        if isinstance(input_data, list):

            if isinstance(cfg, list) and (len(cfg) != 1 and len(cfg) != len(input_data)):
                raise Exception('Options list must be same length as input data')

            if isinstance(cfg, BadassConfig):
                cfg = [cfg] * len(input_data)
            elif len(cfg) == 1:
                cfg = [cfg[0]] * len(input_data)

            inputs = []
            for ind, opt in zip(input_data, cfg):
                res = cls.read_inputs(ind, opt)
                if isinstance(res, list):
                    inputs.extend(res)
                else:
                    inputs.append(res)
            return inputs

        if isinstance(input_data, dict):
            return cls.from_dict(input_data, cfg)

        if isinstance(input_data, pathlib.Path):
            return cls.from_path(input_data, cfg)

        # Check if string path
        if isinstance(input_data, str):
            if pathlib.Path(input_data).exists():
                return cls.from_path(input_data, cfg)

        return cls.from_format(input_data, cfg)


class LogRebinReader(BadassReader):

    @classmethod
    def get_velscale(cls, ctx):
        plot = ctx.cfg.io.plots.debug_plots

        if plot:
            fig, ax = plt.subplots()
            ax.step(ctx.fit_wave, ctx.fit_flux, label='Original')

        # rebin in observed frame
        ctx.fit_flux, log_lam, velscale = log_rebin(ctx.obs_wave, ctx.fit_flux, velscale=None, flux=False, oversample=ctx.cfg.fit.log_rebin_oversample)

        ctx.fit_err, _, _ = log_rebin(ctx.obs_wave, ctx.fit_err, velscale=velscale, flux=False, oversample=ctx.cfg.fit.log_rebin_oversample)
        ctx.obs_wave = np.exp(log_lam)
        ctx.fit_wave = to_rest(ctx.obs_wave, z=ctx.source.target.z)

        if plot:
            ax.step(ctx.fit_wave, ctx.fit_flux, label='Log Rebin')
            ax.legend()
            plt.savefig(ctx.cfg.io.output_dir.joinpath('log_rebin.png'))

        return velscale
