

const Dialog = ({ open, onOpenChange, children }: any) => {
    if (!open) return null;
    return (
        <div className="fixed inset-0 z-50 flex items-center justify-center">
            <div className="fixed inset-0 bg-black/50" onClick={() => onOpenChange && onOpenChange(false)} />
            {children}
        </div>
    )
}
const DialogContent = ({ children, className }: any) => <div className={`relative z-50 grid w-full max-w-lg gap-4 border bg-white p-6 shadow-lg duration-200 sm:rounded-lg ${className || ''}`}>{children}</div>
const DialogHeader = ({ children, className }: any) => <div className={`flex flex-col space-y-1.5 text-center sm:text-left ${className || ''}`}>{children}</div>
const DialogFooter = ({ children, className }: any) => <div className={`flex flex-col-reverse sm:flex-row sm:justify-end sm:space-x-2 ${className || ''}`}>{children}</div>
const DialogTitle = ({ children, className }: any) => <h2 className={`text-lg font-semibold leading-none tracking-tight ${className || ''}`}>{children}</h2>
const DialogDescription = ({ children, className }: any) => <p className={`text-sm text-slate-500 ${className || ''}`}>{children}</p>

export { Dialog, DialogContent, DialogHeader, DialogFooter, DialogTitle, DialogDescription }
