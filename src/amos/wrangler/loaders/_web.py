"""Tools that download files and read the links of web pages.

They work outside of a project as well as in the `download` loader, and take
any session with a `get` method like a `requests.Session` (such as a fake
one in tests), so that a package built on `amos` can use its own.

Contents:
    download_file: downloads a file, unless it was downloaded before.
    download_linked_file: downloads the file that a link on a web page names.
    find_links: returns the addresses of the links on a web page with chosen
        words.
    open_session: returns a session that identifies `amos` to servers.
    page_links: returns the address and words of each link on a web page.
    logger: the module's logger, which reports the files that are
        downloaded.
    _CHUNK: bytes of a download that are written to its file at a time.
    _PARTIAL: added to the name of a file while it is being downloaded.
    _REPLACE_ATTEMPTS: times a finished download is moved to its name
        before the error is raised.
    _REPLACE_PAUSE: seconds between the first attempts to move a finished
        download to its name, which grows with each attempt.
    _ORIGIN: ends the name of the file that keeps a hash of the URL that a
        file came from.
    _SCHEMES: schemes of the URLs that can be downloaded.
    _USER_AGENT: sent with each request, since some servers refuse requests
        without one.
    _VERSION: ends the name of the file that says which version of a file a
        download that stopped has part of.

"""

from __future__ import annotations

import contextlib
import fnmatch
import functools
import hashlib
import html.parser
import http
import logging
import pathlib
import time
import urllib.parse
import uuid
import zipfile
from collections.abc import Iterator
from typing import Any

import requests

from ...core import options, utilities

logger = logging.getLogger(__name__)

# Bytes of a download that are written to its file at a time.
_CHUNK: int = 8 * 1024 * 1024
# Added to the name of a file while it is being downloaded, so that a
# download that stops is never mistaken for the whole file.
_PARTIAL: str = '.part'
# Windows refuses to move a file onto a name while another file is being
# moved onto it (or while the file there is open), so moves are tried again.
_REPLACE_ATTEMPTS: int = 10
_REPLACE_PAUSE: float = 0.05
# The ends of the names of the hidden files beside a download: one that keeps
# a hash of the URL that the file came from, and one that keeps what the
# server called the version of a file that has only partly arrived.
_ORIGIN: str = '.origin'
_VERSION: str = '.version'
# Schemes of the URLs that can be downloaded.
_SCHEMES: frozenset[str] = frozenset({'http', 'https'})
# Sent with each request, since some servers refuse requests without one.
_USER_AGENT: str = 'amos (https://github.com/WithPrecedent/amos)'


class _LinkExtractor(html.parser.HTMLParser):
    """Collects the links of a web page, with the words of each.

    `html.parser.HTMLParser` reads the markup and calls the `handle_...`
    methods for each tag and piece of text, which this class records. Feed it
    markup with `feed`, call `close`, and read `links`.

    Attributes:
        links: the address ("href") and the words of each link found so far,
            in the order of the page. The words are a `list` of the pieces
            of text in the link.
        inside: whether the parser is inside a link, so that text belongs to
            the last of `links`.

    """

    """ Initialization Methods """

    # pydoclint wants `__init__` documented in the class's docstring.
    def __init__(self) -> None:
        super().__init__(convert_charrefs = True)
        self.links: list[tuple[str, list[str]]] = []
        self.inside: bool = False
        self.base_href: str | None = None

    """ Public Methods """

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]]) -> None:
        """Starts a link at an "a" tag that has an address.

        Args:
            tag: name of the tag, in lower case.
            attrs: the tag's attributes, as pairs of names and values.

        """
        if tag == 'base' and self.base_href is None:
            href = dict(attrs).get('href')
            if href:
                self.base_href = href
        elif tag == 'a':
            address = dict(attrs).get('href')
            self.inside = bool(address)
            if address:
                self.links.append((address, []))

    def handle_endtag(self, tag: str) -> None:
        """Ends a link at the closing "a" tag.

        Args:
            tag: name of the tag, in lower case.

        """
        if tag == 'a':
            self.inside = False

    def handle_data(self, data: str) -> None:
        """Records text that is inside a link.

        Args:
            data: text between tags.

        """
        if self.inside:
            self.links[-1][1].append(data)


""" Public Functions """


def download_file(
    url: str,
    path: pathlib.Path | str,
    *,
    refresh: bool = False,
    timeout: float | None = None,
    session: Any = None,
    resume: bool = False,
    required_member: str | None = None,
    same_source: bool = False) -> pathlib.Path:
    """Downloads a file, unless it was downloaded before.

    The file is written beside `path` (with ".part" added to its name) as it
    arrives, and is renamed to `path` once it is whole, so a download that
    stops is never mistaken for the data. Large files (even of many
    gigabytes) are written a piece at a time, so they need little memory.

    A hidden file beside `path` (its name with "." before it and ".origin"
    after it) keeps a hash of `url`, to tell whether the file at `path` came
    from the same address.

    Args:
        url: the address of the file (http or https).
        path: where to save it. Its folder is made if needed, and "~" is the
            user's home folder.
        refresh: whether to download the file even if there is one at
            `path`. Defaults to `False`.
        timeout: seconds to wait for the server to answer. Defaults to
            `None`, which uses `options._DOWNLOAD_TIMEOUT` (read when the
            file is downloaded).
        session: an object with a `get` method like a `requests.Session`.
            Defaults to `None`, in which case `open_session` makes one.
        resume: whether to continue a download that stopped (whose ".part"
            file is still there) instead of starting over, if the server
            sends parts of files and the file has not changed since (which it
            says with an "ETag" or "Last-Modified" header: without one, the
            download starts over). A download that stops keeps its ".part"
            file, which two downloads at once must not share. Defaults to
            `False`, in which case a download that fails leaves no file
            behind.
        required_member: a pattern (with "*" and "?", as in `fnmatch`) that
            the name of a file in the downloaded zip archive must match
            before the archive is saved, such as "*caseCentered*.csv" to be
            sure that a link led to the right file. Defaults to `None`, in
            which case the download is not checked.
        same_source: whether to raise an error (rather than log a warning) if
            the file at `path` was downloaded from another URL. Loaders do if
            they named the file from its URL, since files of two sites can
            have the same name. Defaults to `False`, since the caller chose
            `path`, and the address of a file can change (such as one that
            is signed anew each day).

    Raises:
        OSError: if the download stopped before the whole file arrived.
        ValueError: if the scheme of `url` is not http or https, or the
            download is not a zip archive with a file that matches
            `required_member`, or (with `same_source`) the file at `path`
            came from another URL.
        requests.HTTPError: if the server refuses the request (or whatever
            the `raise_for_status` method of `session`'s responses raises).

    Returns:
        The path of the file.

    """
    path = pathlib.Path(path).expanduser()
    origin = path.with_name(f'.{path.name}{_ORIGIN}')
    source = hashlib.sha256(url.encode('utf-8')).hexdigest()
    if path.is_file() and not refresh:
        if origin.is_file() and origin.read_text(encoding = 'utf-8') != source:
            message = (
                f'{path} was downloaded from another URL than '
                f'{_redacted(url)}: set "file_name" to keep both, or '
                f'"refresh" to replace it')
            if same_source:
                raise ValueError(message)
            logger.warning(message)
        return path
    _check_scheme(url)
    path.parent.mkdir(parents = True, exist_ok = True)
    # Only a download that can be resumed has a name that another can share.
    unique = '' if resume else f'.{uuid.uuid4().hex}'
    partial = path.with_name(f'{path.name}{unique}{_PARTIAL}')
    # What the server called the version of the file that `partial` holds.
    version = path.with_name(f'.{path.name}{_VERSION}')
    start = (
        partial.stat().st_size
        if resume and partial.is_file() and version.is_file() else 0)
    # Offsets count the bytes of the file, not of a compressed copy of it.
    headers = {'Accept-Encoding': 'identity'}
    if start:
        headers['Range'] = f'bytes={start}-'
        headers['If-Range'] = version.read_text(encoding = 'utf-8')
    seconds = options._DOWNLOAD_TIMEOUT if timeout is None else timeout
    with _managed_session(session) as active:
        response = active.get(
            url, headers = headers, stream = True, timeout = seconds)
        status = getattr(response, 'status_code', http.HTTPStatus.OK)
        refused = (
            bool(start)
            and status == http.HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
        # There is nothing left to send if all of the file had arrived.
        whole = refused and (
            _header(response, 'Content-Range') == f'bytes */{start}')
        if refused and not whole:
            _close(response)
            partial.unlink(missing_ok = True)
            start = 0
            response = active.get(
                url,
                headers = {'Accept-Encoding': 'identity'},
                stream = True,
                timeout = seconds)
            status = getattr(response, 'status_code', http.HTTPStatus.OK)
        try:
            if not whole:
                response.raise_for_status()
                final_url = getattr(response, 'url', None)
                if isinstance(final_url, str) and final_url:
                    _check_scheme(final_url)
                # A server that does not send parts of files, or whose file
                # has changed, sends the whole file.
                partly = bool(start) and (
                    status == http.HTTPStatus.PARTIAL_CONTENT)
                if resume and not partly:
                    _save_version(response, version)
                expected = _length(response)
                written = _write(response, partial, append = partly)
                _check_length(written, expected, url, resume = resume)
            if required_member is not None:
                _check_member(partial, required_member, url)
            _replace(partial, path)
            origin.write_text(source, encoding = 'utf-8')
            version.unlink(missing_ok = True)
        except BaseException as error:
            # A whole file that is the wrong one cannot be resumed.
            if not resume or isinstance(error, ValueError):
                partial.unlink(missing_ok = True)
                version.unlink(missing_ok = True)
            raise
        finally:
            _close(response)
    logger.info('downloaded %s to %s', path.name, path.parent)
    return path


def download_linked_file(
    url: str,
    link: str,
    folder: pathlib.Path | str,
    *,
    file_name: str | None = None,
    refresh: bool = False,
    timeout: float | None = None,
    session: Any = None,
    resume: bool = False,
    required_member: str | None = None) -> pathlib.Path:
    """Downloads the file that a link on a web page names.

    Some sites link to the newest release of their data from a page, with
    the same words each time but a new address, so the file is found by the
    words of its link. If several links have those words, each one is tried
    in the order of the page until one leads to a zip archive with a file
    that matches `required_member`, or else the first one is used.

    Args:
        url: the address of the page.
        link: the words of the link, which are compared without regard to
            case or spacing (such as "CSV Organized by Supreme Court
            Citation").
        folder: the folder to save the file in. "~" is the user's home
            folder.
        file_name: name to save the file as, which may include folders.
            Defaults to `None`, in which case the last part of the path of
            the link's address is used.
        refresh: whether to download the file even if `folder` has it. With
            no `file_name`, the page is always read, to name the file.
            Defaults to `False`.
        timeout: seconds to wait for the server to answer. Defaults to
            `None`, which uses `options._DOWNLOAD_TIMEOUT`.
        session: an object with a `get` method like a `requests.Session`.
            Defaults to `None`, in which case `open_session` makes one.
        resume: whether to continue a download that stopped. Defaults to
            `False`.
        required_member: a pattern (with "*" and "?") that the name of a file
            in the downloaded zip archive must match (see `download_file`).
            Defaults to `None`.

    Raises:
        LookupError: if no link on the page has the words of `link`.
        ValueError: if no link with those words leads to a zip archive with
            a file that matches `required_member`.

    Returns:
        The path of the file.

    """
    folder = pathlib.Path(folder).expanduser()
    if file_name:
        target = utilities.safe_path(folder, file_name)
        if target.is_file() and not refresh:
            return target
    with _managed_session(session) as active:
        addresses = find_links(url, link, session = active, timeout = timeout)
        if not addresses:
            message = f'there is no link to {link!r} on {url}'
            raise LookupError(message)
        fetch = functools.partial(
            download_file,
            refresh = refresh,
            timeout = timeout,
            session = active,
            resume = resume,
            required_member = required_member,
            same_source = not file_name)
        # Each address but the last is tried in turn, and the last one's error
        # (if every one fails) is the one raised.
        for address in addresses[:-1]:
            try:
                destination = utilities.safe_path(
                    folder, file_name or _name_of(address))
                return fetch(address, destination)
            except ValueError as error:
                logger.info('skipped %s: %s', address, error)
        last = addresses[-1]
        destination = utilities.safe_path(folder, file_name or _name_of(last))
        return fetch(last, destination)


def find_links(
    url: str,
    words: str,
    *,
    session: Any = None,
    timeout: float | None = None) -> list[str]:
    """Returns the addresses of the links on a web page with chosen words.

    Args:
        url: the address of the page.
        words: the words of the links, which are compared without regard to
            case or spacing.
        session: an object with a `get` method like a `requests.Session`.
            Defaults to `None`, in which case `open_session` makes one.
        timeout: seconds to wait for the server to answer. Defaults to
            `None`, which uses `options._DOWNLOAD_TIMEOUT`.

    Returns:
        The full address of each link with those words, in the order of the
            page, without repeats.

    """
    wanted = ' '.join(words.split()).casefold()
    found = [
        address
        for address, text in page_links(url, session = session, timeout = timeout)
        if text.casefold() == wanted]
    return list(dict.fromkeys(found))


def open_session(session: Any = None) -> Any:
    """Returns a session that identifies `amos` to servers.

    Args:
        session: an object with a `get` method like a `requests.Session`.
            Defaults to `None`.

    Returns:
        `session`, or a new `requests.Session` that sends `_USER_AGENT` if it
            is `None`.

    """
    if session is None:
        session = requests.Session()
        session.headers.update({'User-Agent': _USER_AGENT})
    return session


def page_links(
    url: str,
    *,
    session: Any = None,
    timeout: float | None = None) -> list[tuple[str, str]]:
    """Returns the address and words of each link on a web page.

    Args:
        url: the address of the page.
        session: an object with a `get` method like a `requests.Session`.
            Defaults to `None`, in which case `open_session` makes one.
        timeout: seconds to wait for the server to answer. Defaults to
            `None`, which uses `options._DOWNLOAD_TIMEOUT`.

    Raises:
        ValueError: if the scheme of `url` is not http or https.

    Returns:
        The full address (relative ones are joined to `url`) and the words of
            each link, in the order of the page. The words are on one line,
            with single spaces.

    """
    _check_scheme(url)
    seconds = options._DOWNLOAD_TIMEOUT if timeout is None else timeout
    with _managed_session(session) as active:
        response = active.get(url, timeout = seconds)
        try:
            response.raise_for_status()
            markup = response.text
            final_url = getattr(response, 'url', None)
            base_url = (
                final_url if isinstance(final_url, str) and final_url else url)
        finally:
            _close(response)
    extractor = _LinkExtractor()
    extractor.feed(markup)
    extractor.close()
    if extractor.base_href:
        base_url = urllib.parse.urljoin(base_url, extractor.base_href)
    return [
        (urllib.parse.urljoin(base_url, address),
         ' '.join(''.join(words).split()))
        for address, words in extractor.links]


""" Private Functions """


@contextlib.contextmanager
def _managed_session(session: Any = None) -> Iterator[Any]:
    """Yields `session`, closing a newly created `requests.Session` on exit."""
    owned = session is None
    active = open_session(session)
    try:
        yield active
    finally:
        if owned:
            _close(active)


def _check_length(
    written: int,
    expected: int | None,
    url: str,
    *,
    resume: bool) -> None:
    """Checks that a download wrote as many bytes as the server said.

    Args:
        written: the number of bytes written.
        expected: the number that the server said it would send, or `None`
            if it did not say.
        url: the address of the file, for the message.
        resume: whether the download can be resumed, for the message.

    Raises:
        OSError: if fewer (or more) bytes were written.

    """
    if expected is not None and written != expected:
        message = (
            f'the download of {url} stopped after {written} of {expected} '
            f'bytes')
        if resume:
            message += ': download it again to resume'
        raise OSError(message)


def _check_member(path: pathlib.Path, pattern: str, url: str) -> None:
    """Checks that a zip archive has a file whose name matches `pattern`.

    Args:
        path: path of the downloaded file.
        pattern: a pattern with "*" and "?", as in `fnmatch`.
        url: where the file came from, for the message.

    Raises:
        ValueError: if the file is not a zip archive, or none of its files
            match.

    """
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except zipfile.BadZipFile:
        names = None
    if names is None or not any(
        fnmatch.fnmatchcase(name, pattern) for name in names):
        holds = 'is not a zip archive' if names is None else f'holds {names}'
        message = (
            f'the file at {url} should be a zip archive with a file named '
            f'like {pattern!r}, but it {holds}')
        raise ValueError(message)


def _check_scheme(url: str) -> None:
    """Checks that `url` can be downloaded.

    Args:
        url: a URL.

    Raises:
        ValueError: if its scheme is not http or https.

    """
    if urllib.parse.urlparse(url).scheme not in _SCHEMES:
        message = f'only http and https URLs can be downloaded, not {url!r}'
        raise ValueError(message)


def _close(response: Any) -> None:
    """Closes a response, if it can be closed.

    Args:
        response: a response from a session.

    """
    close = getattr(response, 'close', None)
    if callable(close):
        close()


def _header(response: Any, name: str) -> str:
    """Returns a header of a response.

    Args:
        response: a response from a session.
        name: name of the header.

    Returns:
        Its value, or an empty `str` if the response does not have it.

    """
    headers = getattr(response, 'headers', None) or {}
    return str(headers.get(name) or '')


def _length(response: Any) -> int | None:
    """Returns the number of bytes that a response says it sends.

    Args:
        response: a response from a session.

    Returns:
        Its "Content-Length", or `None` if it does not say (or the content
            is compressed for the trip, so that the length is not that of
            the file).

    """
    headers = getattr(response, 'headers', None) or {}
    if headers.get('Content-Encoding'):
        return None
    try:
        return int(headers['Content-Length'])
    except (KeyError, TypeError, ValueError):
        return None


def _name_of(url: str) -> str:
    """Returns the name of the file at `url`.

    Args:
        url: a URL.

    Raises:
        ValueError: if the URL's path does not end in a name.

    Returns:
        The last part of the URL's path.

    """
    path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
    name = pathlib.PurePosixPath(path).name
    if (
        not name
        or name in {'.', '..'}
        or '\\' in name
        or '/' in name
        or ':' in name):
        message = (
            f'{url!r} does not end in a valid file name: set "file_name" '
            f'(such as "data.csv")')
        raise ValueError(message)
    return name


def _redacted(url: str) -> str:
    """Returns a URL without the parts that can hold a password or token.

    Args:
        url: a URL, or any other source of data.

    Returns:
        The URL without a user name and password, and with "<redacted>" in
            place of its query, or `url` itself if it is not an http or https
            URL.

    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in _SCHEMES:
        return url
    return urllib.parse.urlunsplit((
        parts.scheme,
        parts.netloc.rpartition('@')[2],
        parts.path,
        '<redacted>' if parts.query else '',
        ''))


def _replace(source: pathlib.Path, target: pathlib.Path) -> None:
    """Moves a file to a name, replacing any file with that name.

    On Windows, a move fails with "Access is denied" while another file is
    being moved onto `target` (as when two downloads of one file finish at
    once) or while the file there is open, so the move is tried again after
    a pause that grows with each attempt.

    Args:
        source: the file to move.
        target: its new name.

    Raises:
        PermissionError: if the move still fails after `_REPLACE_ATTEMPTS`
            attempts.

    """
    for attempt in range(1, _REPLACE_ATTEMPTS + 1):
        try:
            source.replace(target)
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS:
                raise
            time.sleep(_REPLACE_PAUSE * attempt)
        else:
            return


def _save_version(response: Any, path: pathlib.Path) -> None:
    """Keeps what a server calls the version of a file that it sends.

    Sent back as "If-Range", it makes the server send the rest of the file
    only if the file has not changed, and otherwise all of it.

    Args:
        response: a response from a session.
        path: the file to write it to, which is removed if the server does
            not name the version.

    """
    tag = _header(response, 'ETag')
    # A weak tag does not promise that the bytes are the same.
    strong = '' if tag.startswith('W/') else tag
    version = strong or _header(response, 'Last-Modified')
    if version:
        path.write_text(version, encoding = 'utf-8')
    else:
        path.unlink(missing_ok = True)


def _write(response: Any, path: pathlib.Path, *, append: bool) -> int:
    """Writes the content of a response to a file.

    Args:
        response: a response from a session. Its content is read a piece at
            a time with `iter_content` if it has that method, and otherwise
            from `content`.
        path: the file to write.
        append: whether to add to the end of the file instead of replacing
            it.

    Returns:
        The number of bytes written.

    """
    pieces = (
        response.iter_content(chunk_size = _CHUNK)
        if hasattr(response, 'iter_content') else [response.content])
    written = 0
    with path.open('ab' if append else 'wb') as file:
        for piece in pieces:
            if piece:
                file.write(piece)
                written += len(piece)
    return written
