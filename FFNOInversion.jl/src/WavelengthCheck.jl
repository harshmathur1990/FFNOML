# The wavelength zero of observed lines. The files' calibrations differ: a line's core can lie several km/s from where the
# Sun and the observer put it. The data are taken as they are (the user subtracts the zero from the velocities, e.g. by the
# convective blueshift of Fe I 6173); this only says so, before an inversion makes a velocity of it.

const _LINE_SHIFT_WARNING_M_S=2000.0
const _FE_LINES_M=(6173.334e-10,6301.501e-10,6302.494e-10)
"""Laboratory wavelengths [m, air] of the lines checked: the FFNO's (`FFNO_REFERENCE_NM`) and Fe I 6173, 6301, 6302."""
_checked_lines()=[1e-9.*reduce(vcat,collect.(values(FFNO_REFERENCE_NM)));_FE_LINES_M...]
"""The rest wavelengths [m, air] an observation's core is compared with, each with its source, as its window synthesizes
the lines. `:air`: the laboratory ones. `:atom`: its FFNO lines (`atom_lines`, the FFNO lines of its window, see
`ffno_lines_by_region`) at their atom files' level energies, and the laboratory ones of every other line (a Kurucz line
keeps its list's). The components of a sublevel atom's line (the hydrogen fine structure, a few km/s apart) count as
their parent line, at its wavelength in the atom's energies: the observed core is their blend, and the nearest
component would take up part of a real shift."""
function _checked_lines(line_center::Symbol,atom_lines)
    laboratory=[(l,"laboratory") for l in _checked_lines()]
    line_center===:atom && !isempty(atom_lines) || return laboratory
    synthesized=[r for r in (_reference_vacuum_nm(l.atomic_number,something(l.reference_vacuum_nm,l.atom_vacuum_nm)) for l in atom_lines) if r!==nothing]
    others=[(l,s) for (l,s) in laboratory if !any(r->isapprox(_air_to_vacuum_nm(1e9l),r;rtol=1e-7),synthesized)]
    [[(1e-9*_vacuum_to_air_nm(v),"atom file's") for v in unique(_parent_atom_vacuum_nm(l) for l in atom_lines)];others]
end
"""The vacuum wavelength [nm] in the atom's energies of a line's parent: the line's own for an ordinary atom; for a
sublevel atom's component (its reference is its parent's laboratory wavelength plus its offset from the parent in the
atom's energies, `ffno_atom_lines`) the atom wavelength less that offset. Without a laboratory wavelength the line's own."""
function _parent_atom_vacuum_nm(line::FFNOLine)
    line.reference_vacuum_nm===nothing && return line.atom_vacuum_nm
    laboratory=_reference_vacuum_nm(line.atomic_number,line.reference_vacuum_nm)
    laboratory===nothing ? line.atom_vacuum_nm : line.atom_vacuum_nm-(line.reference_vacuum_nm-laboratory)
end

"""The core of a line profile: the vertex of the parabola through its lowest sample and that sample's neighbours, or
`nothing` when the lowest sample is an end of the window."""
function _line_core(wave,profile)
    k=argmin(profile);1<k<length(wave) || return nothing
    a,b=wave[k-1]-wave[k],wave[k+1]-wave[k];p,q=profile[k-1]-profile[k],profile[k+1]-profile[k]
    d=a*q-b*p;d==0 ? wave[k] : wave[k]+(a^2*q-b^2*p)/2d
end

"""The velocity away from the observer [m/s] of the photosphere's rotation at pixel (x, y) of the image, sidereal rate
14.713 − 2.396 sin²B − 1.787 sin⁴B °/day (Snodgrass & Ulrich 1990); 0 without a pointing or off the disc."""
function _rotation_velocity(o::ObservationFile,x,y)
    isempty(o.wcs) || o.observer===nothing ? (return 0.0) : nothing
    q=SolarObserver(;lon_deg=o.observer[1],lat_deg=o.observer[2],distance_m=o.observer[3])
    p=hpc_to_hgs_surface(q,pixel_to_world(ZenithalWCS(o.wcs),x,y)...);p===nothing && return 0.0
    s2=(p[3]/_norm(p))^2;rate=deg2rad(14.713-2.396s2-1.787s2^2)/86400
    -_dot((-rate*p[2],rate*p[1],0.0),_unit(_sub(_scale(q.distance_m,q.z),p)))
end

"""
The shift of an observation's line core [m/s, away from the observer] that the Sun's rotation does not explain, or
`nothing` when no checked line lies in its window or its core is not in it. The core is that of the mean Stokes I profile
of the fitted pixels, so granulation, oscillations and most flows average out.
"""
function _line_shift(d,ob;line_center::Symbol=:air,atom_lines=FFNOLine[])
    e=d["observation"];w=ob.wavelength
    lines=filter(l->first(w)<first(l)<last(w),_checked_lines(line_center,atom_lines));isempty(lines) && return nothing
    profile=[_nan_mean(ifelse.(@view(ob.mask[l,1,:,:]).>0,@view(ob.intensity[l,1,:,:]),NaN)) for l in eachindex(w)]
    all(isfinite,profile) || return nothing
    core=_line_core(w,profile);core===nothing && return nothing
    line,source=lines[argmin([abs(first(l)-core) for l in lines])];rotation=e["rotation_m_s"]
    (;line,core,rotation,source,shift=(core/line-1)*299792458.0-rotation)
end

"""Logs every observation's line shift (`_line_shift`) and warns of one above 2 km/s, and of two lines that differ by more
than that: one zero cannot be subtracted from the velocities of a fit whose lines have different ones."""
function _check_line_shifts(datasets,observations;line_center::Symbol=:air,atom_lines=FFNOLine[])
    # one list for every dataset, or one per dataset (`_check_atom_lines`)
    per=atom_lines isa AbstractVector{<:FFNOLine} ? fill(atom_lines,length(datasets)) : atom_lines
    found=[(String(d["name"]),_line_shift(d,ob;line_center,atom_lines=lines)) for (d,ob,lines) in zip(datasets,observations,per)
        if haskey(d,"observation")]
    found=[(n,s) for (n,s) in found if s!==nothing];km(x)=round(x/1e3;digits=2);angstrom(x)=round(1e10x;digits=3)
    for (name,s) in found
        text="observation $name: its mean line core is at $(angstrom(s.core)) Å, $(km(s.shift)) km/s from the $(s.source) "*
            "$(angstrom(s.line)) Å after the Sun's rotation ($(km(s.rotation)) km/s)"
        abs(s.shift)>_LINE_SHIFT_WARNING_M_S ? (@warn text*". Its wavelength zero is probably off (or the field has a mean flow): "*
            "the fitted vlos will hold this shift; subtract the zero from it afterwards, and leave room for it in the vlos bounds") :
            @info(text)
    end
    if length(found)>1
        low=argmin(x->x[2].shift,found);high=argmax(x->x[2].shift,found);spread=high[2].shift-low[2].shift
        spread>_LINE_SHIFT_WARNING_M_S && @warn "observations $(low[1]) and $(high[1]): their wavelength zeros differ by "*
            "$(km(spread)) km/s. One velocity cannot fit both and no later subtraction removes it: correct the wavelengths of the data"*
            (line_center===:atom ? "" : " (or, if the data were made with the atom files' wavelengths, set [physics] line_center = \"atom\")")
    end
    found
end

"""Per dataset, the FFNO lines its window synthesizes (`ffno_lines_by_region`) when the check compares with them
(`[physics] line_center = "atom"`), else none: the atom files are read only then."""
function _check_atom_lines(config)
    datasets=config.multi_camera.datasets;none=[FFNOLine[] for _ in datasets]
    config.line_center===:atom && !isempty(config.models.ffno) && all(isfile,values(ffno_atom_files(config.models))) || return none
    byregion=ffno_lines_by_region(config);names=config.multi_camera.line_names
    [reduce(vcat,(byregion[i] for i in findall(in(get(d,"lines",String[])),names));init=FFNOLine[]) for d in datasets]
end
