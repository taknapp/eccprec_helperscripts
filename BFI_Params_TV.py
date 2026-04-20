from __future__ import division
import re
import os
import argparse

import matplotlib
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

import numpy as np
import scipy
from functools import partial
import gw_eccentricity as gwecc
import sys
from pyseobnr.generate_waveform import generate_modes_opt
from scipy.optimize import Bounds
import multiprocessing
from collections import OrderedDict


def parse_input_file(filepath):
    """
    Parse a .input file with:
      - # comments
      - $Keyword = value;        (scalar)
      - $Keyword = [a, b, c];    (bracket array)
      - $Keyword = (a, b, c);    (paren array)
      - Empty values ($Key = ;)  -> None
    """
    data = {}

    with open(filepath, 'r') as f:
        content = f.read()

    def cast(raw):
        """Auto-cast a string to int, float, or str."""
        raw = raw.strip()
        if raw == '':
            return None
        if re.fullmatch(r'-?\d+', raw):
            return int(raw)
        if re.fullmatch(r'-?\d*\.\d+([eE][+-]?\d+)?', raw):
            return float(raw)
        if raw.startswith('"') and raw.endswith('"'):
            return raw[1:-1]
        return raw

    def parse_list(inner):
        """Parse comma-separated values inside brackets/parens."""
        return [cast(v) for v in inner.split(',')]

    # Match: $Key = [...]; or $Key = (...);
    array_pattern = re.compile(
        r'^\$(\w+)\s*=\s*[\[\(](.*?)[\]\)];',
        re.MULTILINE
    )

    # Match: $Key = value;  (scalar, including empty)
    scalar_pattern = re.compile(
        r'^\$(\w+)\s*=\s*(.*?);',
        re.MULTILINE
    )

    # Collect array keys first so scalars don't double-match them
    array_keys = set()
    for match in array_pattern.finditer(content):
        key = match.group(1)
        inner = match.group(2).strip()
        data[key] = parse_list(inner)
        array_keys.add(key)

    # Parse scalars, skipping any already parsed as arrays
    for match in scalar_pattern.finditer(content):
        key = match.group(1)
        if key in array_keys:
            continue
        data[key] = cast(match.group(2))

    return data

# ------------------------------------------

def CallEOB(e, omega0, mean_ano, additional_settings):
    time, hlm, model = generate_modes_opt(
        additional_settings["q"],
        additional_settings["chi_1"],
        additional_settings["chi_2"],
        omega0,
        eccentricity=e,
        rel_anomaly=mean_ano,
        approximant="SEOBNRv5EHM",
        settings=additional_settings["settings"],
        debug=True,
    )

    time_dyn, r, phi, pr, pphi, ecc, z, x, H, Omega = model.dynamics.T

    return time, hlm, r, Omega, pr, z, time_dyn, ecc, phi

# ------------------------------------------

def compute_Tref(time_dyn, phi):
    return time_dyn[(np.abs(phi - 2*np.pi)).argmin()]

# ------------------------------------------

def DiffOfTargetAndEOBTMerger_Tref(
    init_guesses, TargetEcc, TargetTMerger, additional_settings
):
    try:
        f_min, e_0 = init_guesses

        # eccentricity is monotonically decreasing
        # so ecc at an earlier time MUST be larger
        if e_0 <= 0.95*TargetEcc:
            return 1e10
    
        (time, _, _, Omega, _, _, time_dyn, ecc, phi) = CallEOB(
            e_0, f_min, np.pi, additional_settings,
        )
    
        Tref = compute_Tref(time_dyn, phi)
        e_fit_Tref = ecc[np.abs(np.array(time_dyn) - Tref).argmin()]
        TMerger_fit = time[0]
    
        return (np.abs(TargetTMerger + TMerger_fit)/TargetTMerger)**2 + (np.abs(TargetEcc - e_fit_Tref)/TargetEcc)**2
    except Exception:
        return 1e10

# ------------------------------------------

def TMergerFromEOB(fitting_parameters, mean_ano, additional_settings):
    (
        time,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _
    ) = CallEOB(
        fitting_parameters[0], fitting_parameters[1], mean_ano, additional_settings
    )
    return np.abs(time[0])

# ------------------------------------------

def DiffOfTargetAndEOBNOrbits_Tref(
    init_guesses, TargetEcc, TargetNOrbits, additional_settings
):
    try:
        f_min, e_0 = init_guesses

        # eccentricity is monotonically decreasing
        # so ecc at an earlier time MUST be larger
        if e_0 <= 0.95*TargetEcc:
            return 1e10
    
        (time, _, _, Omega, _, z, time_dyn, ecc, phi) = CallEOB(
            e_0, f_min, np.pi, additional_settings,
        )
    
        Tref = compute_Tref(time_dyn, phi)
        e_fit_Tref = ecc[np.abs(np.array(time_dyn) - Tref).argmin()]

        dT1200_wf = np.abs(time[0] - time[np.argmin(np.abs(time + 1200))])
        t_1200M_idx = np.argmin(np.abs(time_dyn - dT1200_wf))
        NOrbits_fit = (z[t_1200M_idx] - z[0])/(2*np.pi)
    
        return (np.abs(TargetNOrbits - NOrbits_fit)/TargetNOrbits)**2 + (np.abs(TargetEcc - e_fit_Tref)/TargetEcc)**2
    except Exception:
        return 1e10

# ------------------------------------------

def NOrbitsFromEOB(fitting_parameters, mean_ano, additional_settings):
    (time, _, _, Omega, _, z, time_dyn, ecc, _) = CallEOB(
        fitting_parameters[0],
        fitting_parameters[1],
        mean_ano,
        additional_settings,
    )

    dT1200_wf = np.abs(time[0] - time[np.argmin(np.abs(time + 1200))])
    t_1200M_idx = np.argmin(np.abs(time_dyn - dT1200_wf))
    NOrbits_fit = (z[t_1200M_idx] - z[0])/(2*np.pi)

    return NOrbits_fit

# ------------------------------------------

def ParallelProcedure(
    upper_bounds,
    lower_bounds,
    fref,
    mean_anomaly_array,
    additional_settings,
    target_eccentricity,
    rank,
):
    np.random.seed(rank)
    bounds = Bounds(lower_bounds, upper_bounds)

    initial_guess = np.random.random(2) * (upper_bounds - lower_bounds) + lower_bounds
    temp_res = scipy.optimize.minimize(
        FindEquivalentSystem,
        initial_guess,
        args=(
            mean_anomaly_array[np.mod(rank, len(mean_anomaly_array))],
            fref,
            target_eccentricity,
            additional_settings,
        ),
        method="Nelder-Mead",
        bounds=bounds,
        tol=1e-4,
    )
    return temp_res

# ------------------------------------------

def AlignTime(fitting_parameters, fref, additional_settings):
    (time, hlm, _, _, _, _, _, _, _) = CallEOB(
        fitting_parameters[0],
        fitting_parameters[1],
        np.pi,
        additional_settings,
    )
    data_dict = PrepForGWEccentricity(time, hlm)
    return_dict = gwecc.measure_eccentricity(
        fref_in=fref, method="Amplitude", dataDict=data_dict
    )
    return return_dict["gwecc_object"].tref_out

# ------------------------------------------

def FindEquivalentSystem(
    fitting_parameters, mean_anomaly, fref, target_ecc, additional_settings
):
    try:
        (time, hlm, _, _, _, _, _, _, _) = CallEOB(
            fitting_parameters[0],
            fitting_parameters[1],
            np.pi,
            additional_settings,
        )
        data_dict = PrepForGWEccentricity(time, hlm)
        return_dict = gwecc.measure_eccentricity(
            fref_in=fref, method="Amplitude", dataDict=data_dict
        )
        return 100.0 * np.abs(target_ecc - return_dict["eccentricity"]) + np.minimum(
            np.abs(return_dict["mean_anomaly"] - mean_anomaly),
            2 * np.pi - np.abs(return_dict["mean_anomaly"] - mean_anomaly),
        )
    except:
        return 1e3

# ------------------------------------------

def convert_spherical_to_cartesians(a1: float, theta1: float, phi1: float):
    """
    Convert spherical spin coords. to cartesian components
    """

    chi1_x = a1 * np.sin(theta1) * np.cos(phi1)
    chi1_y = a1 * np.sin(theta1) * np.sin(phi1)
    chi1_z = a1 * np.cos(theta1)

    return chi1_x, chi1_y, chi1_z

# ------------------------------------------

def OneOrbitIndex(z):
    return np.argmin(np.abs(z - z[0] - 2 * np.pi))

# ------------------------------------------

def PrepForGWEccentricity(time, hlm):
    data_dict = {}
    data_dict["t"] = time
    data_dict["hlm"] = {}
    data_dict["hlm"][(2, 2)] = hlm["2,2"]
    return data_dict

# ------------------------------------------

def GetBFIParams(params, proj, opts):
    print('in GetBFIParams()')

    # Determine number of digits for this project's RunIDs
    ID_digits = 3

    # Get a dictionary of all elements for the output BFI parameter file
    BFI_params = []

    # EOB settings
    return_modes = [(2, 2)]
    sims_done = opts.startID
    if opts.verbose:
        pdf = PdfPages("generated_sequences.pdf")

    for i, case_params in enumerate(params.keys()):
        q = params[case_params]['q']

        if params[case_params]['SpinCoord'] == 1:
            # spherical coordinates
            chi1x_lst, chi1y_lst, chi1z_lst = convert_spherical_to_cartesians(
                params[case_params]['SpinSpherical1'][0], params[case_params]['SpinSpherical1'][1], params[case_params]['SpinSpherical1'][2]
            )
            chi2x_lst, chi2y_lst, chi2z_lst = convert_spherical_to_cartesians(
                params[case_params]['SpinSpherical2'][0], params[case_params]['SpinSpherical2'][1], params[case_params]['SpinSpherical2'][2]
            )
            chiA = [chi1x_lst, chi1y_lst, chi1z_lst]
            chiB = [chi2x_lst, chi2y_lst, chi2z_lst]
        elif params[case_params]['SpinCoord'] == 2:
            # cartesian coordinates
            chiA = params[case_params]['SpinCartesian1']
            chiB = params[case_params]['SpinCartesian2']

        TargetEcc = params[case_params]['EccTarget']

        if params[case_params]['LengthFlag'] == 1:
            # Norbits
            sim_length = params[case_params]['NOrbitsTarget']
        elif params[case_params]['LengthFlag'] == 2:
            # Tmerger
            sim_length = params[case_params]['TMergerTarget']

        num_sims = params[case_params]['NumSims']

        settings = {
            "return_modes": return_modes,
            "EccIC": 1,
        }

        additional_settings = {}
        additional_settings["q"] = q
        additional_settings["chi_1"] = chiA[-1]
        additional_settings["chi_2"] = chiB[-1]
        additional_settings["settings"] = settings

        initial_guess = np.array([0.01, TargetEcc])

        print('starting target find')
        # instead of using a flag, we just trust that no one's going to run
        # a simulation over 50 orbits or under 50 M
        if sim_length > 50:
            target_system_res = scipy.optimize.minimize(
                DiffOfTargetAndEOBTMerger_Tref,
                initial_guess,
                args=(TargetEcc, sim_length, additional_settings),
                method="Nelder-Mead",
                tol=1e-4,
            )
        else: 
            target_system_res = scipy.optimize.minimize(
                DiffOfTargetAndEOBNOrbits_Tref,
                initial_guess,
                args=(TargetEcc, sim_length, additional_settings),
                method="Nelder-Mead",
                tol=1e-4,
            )

        time, hlm, _, Omega, _, z, _, ecc, _ = CallEOB(
            target_system_res.x[1], target_system_res.x[0], np.pi, additional_settings
        )

        data_dict = PrepForGWEccentricity(time, hlm)

        return_dict = gwecc.measure_eccentricity(
            tref_in=data_dict["t"][int(len(data_dict["t"]) / 2)],
            method="Amplitude",
            dataDict=data_dict,
        )
        ecc_object = return_dict["gwecc_object"]
        bounds = ecc_object.get_fref_bounds()
        fref = 0.5 * (bounds[0] + bounds[1])
        return_dict = gwecc.measure_eccentricity(
            fref_in=fref, method="Amplitude", dataDict=data_dict
        )
        target_eccentricity = return_dict["eccentricity"]

        t = OneOrbitIndex(z)
        mean_anomaly_array = np.linspace(0, 2 * np.pi, int(num_sims), endpoint=False)
        settings = {
            "return_modes": return_modes,
            "EccIC": 0,
        }
        additional_settings["settings"] = settings

        lower_bounds = np.array([ecc[t], Omega[0]])
        upper_bounds = np.array([ecc[0], Omega[t]])
        partial_procedure = partial(
            ParallelProcedure,
            upper_bounds,
            lower_bounds,
            fref,
            mean_anomaly_array,
            additional_settings,
            target_eccentricity,
        )
        
        print('in root finding')
        process = range(int(opts.numRootFinds * num_sims))
        with multiprocessing.Pool() as pool:
            results = pool.map(partial_procedure, process)

        final_object = {}
        final_res = {}
        for l in mean_anomaly_array:
            final_object[l] = 1e10
        for j in process:
            if (
                results[j].fun
                < final_object[mean_anomaly_array[np.mod(j, len(mean_anomaly_array))]]
            ):
                final_res[mean_anomaly_array[np.mod(j, len(mean_anomaly_array))]] = (
                    results[j]
                )
                final_object[mean_anomaly_array[np.mod(j, len(mean_anomaly_array))]] = (
                    results[j].fun
                )
        if opts.verbose:
            for l in mean_anomaly_array:
                time, hlm, _, _, _, _, _, _, _ = CallEOB(
                    final_res[l].x[0], final_res[l].x[1], np.pi, additional_settings
                )
                plt.plot(
                    time - AlignTime(final_res[l].x, fref, additional_settings),
                    np.abs(hlm["2,2"]),
                    label=f"l_ref = {l}",
                )
            plt.xlabel("t-t_ref")
            plt.ylabel("A_{(2,2)}")
            pdf.savefig()
            plt.close()

        for l in mean_anomaly_array:
            if sim_length > 50:
                BFI_params.append(
                    OrderedDict(
                        [
                            ("RunID", str(sims_done).zfill(ID_digits)),
                            ("ZwickyDays", 0),
                            ("q", q),
                            ("chiA", "{},{},{}".format(chiA[0], chiA[1], chiA[2])),
                            ("chiB", "{},{},{}".format(chiB[0], chiB[1], chiB[2])),
                            ("Eccentricity", final_res[l].x[0]),
                            (
                                "TMerger",
                                TMergerFromEOB(final_res[l].x, np.pi, additional_settings),
                            ),
                        ]
                    )
                )
            else: 
                BFI_params.append(
                    OrderedDict(
                        [
                            ("RunID", str(sims_done).zfill(ID_digits)),
                            ("ZwickyDays", 0),
                            ("q", q),
                            ("chiA", "{},{},{}".format(chiA[0], chiA[1], chiA[2])),
                            ("chiB", "{},{},{}".format(chiB[0], chiB[1], chiB[2])),
                            ("Eccentricity", final_res[l].x[0]),
                            (
                                "NOrbits",
                                NOrbitsFromEOB(final_res[l].x, np.pi, additional_settings),
                            ),
                        ]
                    )
                )
            sims_done = sims_done + 1
    if opts.verbose:
        pdf.close()

    return BFI_params

# ------------------------------------------

def WriteOutput(BFI_params, proj):
    filename = proj #ProjectInfo(proj).ParamFile()
    with open(filename, "a") as f:
        for case_params in BFI_params:
            output = " ".join(
                "{}={}".format(key, val) for key, val in case_params.items()
            )
            f.write(output + "\n")
    print("\nSuccessfully wrote parameters to {}".format(filename))

# ------------------------------------------

def Main():
    from argparse import ArgumentParser, RawTextHelpFormatter
    import argparse

    p = ArgumentParser(usage=__doc__, formatter_class=RawTextHelpFormatter)

    p.add_argument("-r", type=str, required=True, help="Project name")

    p.add_argument(
        "--startID",
        type=int,
        default=1,
        help="If specified, the output RunID's will start at this value "
        "(default: %(default)s)",
    )
    p.add_argument(
        "--numRootFinds",
        type=int,
        default=20,
        help="If specified, the number of root finds to perform for each mean anomaly"
        "(default: %(default)s)",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="If specified, generate useful plots.",
    )
    opts = p.parse_args()

    # array of different input files where each holds the remaining parameters constant
    input_files = ["BFI_params.input"]

    # gets back a dictionary of all the input parameters
    params = {}
    for infile in input_files:
        params[infile] = parse_input_file(infile)

    BFI_params = GetBFIParams(params, opts.r, opts)

    WriteOutput(BFI_params, opts.r)


###########################################
if __name__ == "__main__":
    Main()