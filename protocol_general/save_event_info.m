function save_event_info(src_fpath, dst_fpath)
% SAVE_EVENT_INFO Extract the 'event' table from each dataname-keyed psth
%    struct in a real psth .mat file (as saved by asave_psth.m -- one
%    top-level variable per dataname, e.g. m123s3r2) and write a
%    companion sidecar .mat file with the same top-level structure, but
%    each dataname now holds only two plain fields instead of a table:
%
%      event         -- numeric array (table2array of the original table)
%      event_header  -- cell array of column-name strings
%                        (Properties.VariableNames of the original table)
%
%    This exists because MATLAB's `table` class is a proprietary MCOS
%    object that no Python .mat reader (scipy.io, pymatreader, ...) can
%    deserialize -- confirmed empirically, not just a scipy limitation.
%    Plain numeric arrays + cell-array-of-strings are readable by
%    scipy.io.loadmat without issue.
%
%    Datanames whose psth struct has no table-valued 'event' field are
%    written with event=[] and event_header={} (matches
%    pylibkm's Psth.event=None convention on the Python side for an
%    absent/unparseable event field).

    s = load(src_fpath);
    dnames = fieldnames(s);
    out = struct();
    for i = 1:numel(dnames)
        dname = dnames{i};
        psth = s.(dname);
        if isstruct(psth) && isfield(psth, 'event') && istable(psth.event)
            ev_table = psth.event;
            out.(dname).event = table2array(ev_table);
            out.(dname).event_header = ev_table.Properties.VariableNames;
        else
            out.(dname).event = [];
            out.(dname).event_header = {};
        end
    end
    save(dst_fpath, '-struct', 'out');
end
